.PHONY: install lint typecheck test test-unit test-integration clean help

PYTHON  := python3
VENV    := .venv
PIP     := $(VENV)/bin/pip
BIN     := $(VENV)/bin

help:
	@echo ""
	@echo "  install          Create venv and install all dependencies"
	@echo "  lint             Run ruff linter"
	@echo "  typecheck        Run mypy type checker"
	@echo "  test             Run unit tests (no infrastructure required)"
	@echo "  test-unit        Alias for test"
	@echo "  test-integration Run integration tests (requires Docker + Ollama)"
	@echo "  clean            Remove venv and build artefacts"
	@echo ""

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	@echo ""
	@echo "✅  Installation complete."
	@echo "    Copy .env.example to .env and customise as needed."
	@echo "    Then: source $(VENV)/bin/activate"

lint:
	$(BIN)/ruff check src/ tests/

typecheck:
	$(BIN)/mypy src/

test test-unit:
	$(BIN)/pytest tests/unit/ -v

test-integration:
	$(BIN)/pytest tests/integration/ -v

clean:
	rm -rf $(VENV) dist/ build/ .mypy_cache/ .ruff_cache/ .pytest_cache/ __pycache__/
	find . -name "*.pyc" -delete
