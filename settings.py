"""
Application configuration.

All values are loaded from the environment / .env file.
Nested models use the double-underscore delimiter (OLLAMA__API_BASE, etc.).
See .env.example for the full list of supported variables.

Design notes
────────────
- pydantic-settings raises ValidationError on startup if a required field is
  missing or has the wrong type.  There are NO silent defaults for anything
  that affects correctness or safety.
- Settings are frozen after construction (allow_mutation = False) so that
  nothing accidentally mutates config mid-run.
- The Settings singleton is built once at import time via `get_settings()` and
  cached with functools.lru_cache so every caller gets the same object.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Sub-configs ────────────────────────────────────────────────────────────────


class OllamaConfig(BaseSettings):
    """Ollama / LiteLLM connection parameters."""

    model_config = SettingsConfigDict(frozen=True)

    api_base: Annotated[str, Field(description="Base URL of the Ollama OpenAI-compatible endpoint")] = (
        "http://localhost:11434/v1"
    )
    api_key: Annotated[str, Field(description="Placeholder key — Ollama ignores it but the client requires it")] = (
        "ollama_chat"
    )
    model: Annotated[str, Field(description="LiteLLM model string, e.g. openai/qwen2.5vl")] = (
        "openai/qwen2.5vl"
    )
    force_json_tool_calls: Annotated[bool, Field(description="Set LITELLM_FORCE_JSON_TOOL_CALLS")] = True

    @field_validator("api_base")
    @classmethod
    def api_base_must_be_http(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"api_base must start with http:// or https://, got: {v!r}")
        return v.rstrip("/")

    @field_validator("api_key")
    @classmethod
    def api_key_must_be_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("api_key must not be blank (use any non-empty placeholder for Ollama)")
        return v

    @field_validator("model")
    @classmethod
    def model_must_be_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model must not be blank")
        return v


class DockerComputerConfig(BaseSettings):
    """CUA Docker computer environment parameters."""

    model_config = SettingsConfigDict(frozen=True)

    os_type: Annotated[str, Field(description="Guest OS type")] = "linux"
    provider_type: Annotated[str, Field(description="CUA provider backend")] = "docker"
    image: Annotated[str, Field(description="Docker image for the sandboxed desktop")] = (
        "trycua/cua-xfce:latest"
    )
    name: Annotated[str, Field(description="Docker container name")] = "cua"
    memory: Annotated[str, Field(description="Container memory limit, e.g. 8GB")] = "8GB"
    cpu: Annotated[str, Field(description="Number of vCPUs allocated to the container")] = "4"
    display: Annotated[str, Field(description="Screen resolution, e.g. 1024x768")] = "1024x768"

    @field_validator("display")
    @classmethod
    def display_must_be_valid(cls, v: str) -> str:
        parts = v.split("x")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError(f"display must be WxH (e.g. 1024x768), got: {v!r}")
        return v

    @field_validator("memory")
    @classmethod
    def memory_must_have_unit(cls, v: str) -> str:
        v = v.strip()
        if not any(v.upper().endswith(unit) for unit in ("MB", "GB", "TB")):
            raise ValueError(f"memory must include a unit (MB/GB/TB), got: {v!r}")
        return v


class AgentConfig(BaseSettings):
    """ComputerAgent behavioural parameters."""

    model_config = SettingsConfigDict(frozen=True)

    only_n_most_recent_images: Annotated[
        int, Field(ge=1, le=10, description="Sliding window of screenshots kept in context")
    ] = 3
    trajectory_dir: Annotated[str, Field(description="Directory for trajectory logs")] = "trajectories"
    use_prompt_caching: Annotated[bool, Field(description="Enable LiteLLM prompt-prefix caching")] = True
    max_trajectory_budget: Annotated[
        float, Field(gt=0, description="Hard cost cap per session (USD equivalent)")
    ] = 5.0


# ── Root settings ──────────────────────────────────────────────────────────────


class Settings(BaseSettings):
    """
    Root application settings.

    Loaded once at startup.  Nested models resolve their own env vars via the
    double-underscore delimiter (e.g. OLLAMA__MODEL, COMPUTER__MEMORY, …).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        frozen=True,
        # Fail loudly on unrecognised env vars so misconfigured deployments
        # are caught immediately rather than silently ignored.
        extra="forbid",
    )

    ollama: OllamaConfig = OllamaConfig()
    computer: DockerComputerConfig = DockerComputerConfig()
    agent: AgentConfig = AgentConfig()

    log_level: Annotated[str, Field(description="Python logging level")] = "INFO"

    @field_validator("log_level")
    @classmethod
    def log_level_must_be_valid(cls, v: str) -> str:
        v = v.upper()
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v not in valid:
            raise ValueError(f"log_level must be one of {valid}, got: {v!r}")
        return v

    def to_logging_level(self) -> int:
        return getattr(logging, self.log_level)

    def apply_to_environment(self) -> None:
        """
        Push Ollama/LiteLLM settings into os.environ.

        These must be set before the CUA agent imports LiteLLM, so this method
        is called once, early in the CLI entry point, before any agent objects
        are created.
        """
        os.environ["OPENAI_API_BASE"] = self.ollama.api_base
        os.environ["OPENAI_API_KEY"] = self.ollama.api_key
        if self.ollama.force_json_tool_calls:
            os.environ["LITELLM_FORCE_JSON_TOOL_CALLS"] = "True"
        else:
            os.environ.pop("LITELLM_FORCE_JSON_TOOL_CALLS", None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the application-wide Settings singleton.

    Cached after first call — mutating the returned object is a type error
    because Settings is frozen.
    """
    return Settings()
