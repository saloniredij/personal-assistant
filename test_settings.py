"""
Unit tests for cua_agent.config.settings.

Every validator is exercised with both a valid and an invalid input.
Settings.apply_to_environment() is tested to verify it writes the correct
os.environ keys without side-effects on the real environment.
"""

from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from cua_agent.config.settings import (
    AgentConfig,
    DockerComputerConfig,
    OllamaConfig,
    Settings,
)


# ── OllamaConfig ───────────────────────────────────────────────────────────────

class TestOllamaConfig:
    def test_valid_defaults(self) -> None:
        cfg = OllamaConfig()
        assert cfg.api_base == "http://localhost:11434/v1"
        assert cfg.model == "openai/qwen2.5vl"

    def test_api_base_trailing_slash_stripped(self) -> None:
        cfg = OllamaConfig(api_base="http://localhost:11434/v1/")
        assert not cfg.api_base.endswith("/")

    def test_api_base_must_be_http(self) -> None:
        with pytest.raises(ValidationError, match="api_base must start with"):
            OllamaConfig(api_base="ftp://localhost")

    def test_api_key_must_not_be_blank(self) -> None:
        with pytest.raises(ValidationError, match="api_key must not be blank"):
            OllamaConfig(api_key="   ")

    def test_model_must_not_be_blank(self) -> None:
        with pytest.raises(ValidationError, match="model must not be blank"):
            OllamaConfig(model="")


# ── DockerComputerConfig ───────────────────────────────────────────────────────

class TestDockerComputerConfig:
    def test_valid_defaults(self) -> None:
        cfg = DockerComputerConfig()
        assert cfg.display == "1024x768"
        assert cfg.memory == "8GB"

    def test_display_must_be_wxh(self) -> None:
        with pytest.raises(ValidationError, match="display must be WxH"):
            DockerComputerConfig(display="1920*1080")

    def test_display_non_numeric_rejected(self) -> None:
        with pytest.raises(ValidationError, match="display must be WxH"):
            DockerComputerConfig(display="fullhd")

    def test_memory_without_unit_rejected(self) -> None:
        with pytest.raises(ValidationError, match="memory must include a unit"):
            DockerComputerConfig(memory="8192")

    def test_memory_valid_units(self) -> None:
        for unit in ("512MB", "8GB", "1TB"):
            cfg = DockerComputerConfig(memory=unit)
            assert cfg.memory == unit


# ── AgentConfig ────────────────────────────────────────────────────────────────

class TestAgentConfig:
    def test_valid_defaults(self) -> None:
        cfg = AgentConfig()
        assert cfg.only_n_most_recent_images == 3
        assert cfg.max_trajectory_budget == 5.0

    def test_budget_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            AgentConfig(max_trajectory_budget=0.0)

    def test_recent_images_bounds(self) -> None:
        with pytest.raises(ValidationError):
            AgentConfig(only_n_most_recent_images=0)
        with pytest.raises(ValidationError):
            AgentConfig(only_n_most_recent_images=11)

    def test_recent_images_valid_bounds(self) -> None:
        assert AgentConfig(only_n_most_recent_images=1).only_n_most_recent_images == 1
        assert AgentConfig(only_n_most_recent_images=10).only_n_most_recent_images == 10


# ── Settings ───────────────────────────────────────────────────────────────────

class TestSettings:
    def test_log_level_invalid(self) -> None:
        with pytest.raises(ValidationError, match="log_level must be one of"):
            Settings(log_level="VERBOSE")

    def test_log_level_case_insensitive(self) -> None:
        s = Settings(log_level="debug")
        assert s.log_level == "DEBUG"

    def test_apply_to_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """apply_to_environment must write the correct os.environ keys."""
        # Use monkeypatch so we never pollute the real environment.
        captured: dict[str, str] = {}
        monkeypatch.setattr(os, "environ", {**os.environ, **captured})

        s = Settings()
        s.apply_to_environment()

        assert os.environ["OPENAI_API_BASE"] == s.ollama.api_base
        assert os.environ["OPENAI_API_KEY"] == s.ollama.api_key
        assert os.environ.get("LITELLM_FORCE_JSON_TOOL_CALLS") == "True"

    def test_apply_to_environment_no_json_flag_when_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When force_json_tool_calls=False the env var must be absent."""
        monkeypatch.delenv("LITELLM_FORCE_JSON_TOOL_CALLS", raising=False)
        s = Settings(ollama=OllamaConfig(force_json_tool_calls=False))
        s.apply_to_environment()
        assert "LITELLM_FORCE_JSON_TOOL_CALLS" not in os.environ

    def test_to_logging_level(self) -> None:
        import logging
        assert Settings(log_level="DEBUG").to_logging_level() == logging.DEBUG
        assert Settings(log_level="WARNING").to_logging_level() == logging.WARNING
