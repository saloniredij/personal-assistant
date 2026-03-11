# cua-agent

A production-grade local agentic AI system using **Ollama** and **CUA** (Computer-Use Agents).

The agent sees your screen, reasons about what it sees, and executes multi-step tasks through
keyboard / mouse interactions — entirely on your local machine, at zero cloud cost.

---

## Architecture

```
┌─────────────────────────────────────────────┐
│         Your Local Machine                  │
│                                             │
│  ┌──────────────┐      ┌─────────────┐      │
│  │   Ollama     │◄─────│  cua-agent  │      │
│  │ (qwen2.5vl)  │      │  (Python)   │      │
│  └──────────────┘      └──────┬──────┘      │
│                               │             │
│                               ▼             │
│                        ┌─────────────┐      │
│                        │   Docker    │      │
│                        │  Container  │      │
│                        │ (Linux/XFCE)│      │
│                        └─────────────┘      │
└─────────────────────────────────────────────┘
```

**Component responsibilities:**

| Component | Role |
|-----------|------|
| **Ollama** | Serves `qwen2.5vl` locally on an OpenAI-compatible API |
| **TaskRunner** | Drives the reasoning–action loop; manages conversation history |
| **ComputerAgent** | CUA agent: screenshots the desktop, decides actions |
| **Computer** | CUA Docker backend: executes clicks, keystrokes, navigation |

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.12 or 3.13 | 3.14 not yet supported by cua-agent |
| Docker Desktop | latest | Must be running before you start |
| Ollama | latest | [ollama.ai](https://ollama.ai) |

---

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd cua-agent

# 2. Install dependencies
make install

# 3. Activate the virtual environment
source .venv/bin/activate

# 4. Copy and edit config
cp .env.example .env
# Edit .env if your Ollama port or model name differs from the defaults.

# 5. Pull the Ollama model (once)
ollama pull qwen2.5vl

# 6. Start Ollama (if not already running)
ollama serve

# 7. Pull the CUA Docker image (once)
docker pull trycua/cua-xfce:latest
```

---

## Usage

### Run the article's example tasks

```bash
cua-agent \
  --task "Open a text editor" \
  --task "Write a haiku about AI agents" \
  --task "Save the file as haiku.txt"
```

### Run tasks from a file

```bash
# tasks.txt — one instruction per line, blank lines ignored
cat > tasks.txt <<'EOF'
Open Web Browser
Navigate to example.com
Take a screenshot
EOF

cua-agent --task-file tasks.txt
```

### Continue after failures

```bash
cua-agent --task-file tasks.txt --no-abort-on-failure
```

---

## Configuration

All settings are controlled via environment variables (or `.env`).
See `.env.example` for the full list with descriptions.

Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA__API_BASE` | `http://localhost:11434/v1` | Ollama server URL |
| `OLLAMA__MODEL` | `openai/qwen2.5vl` | LiteLLM model string |
| `COMPUTER__MEMORY` | `8GB` | Docker container RAM |
| `COMPUTER__CPU` | `4` | Docker vCPUs |
| `AGENT__MAX_TRAJECTORY_BUDGET` | `5.0` | Hard cost cap per session |
| `AGENT__TRAJECTORY_DIR` | `trajectories/` | Action log output directory |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## Development

```bash
make lint          # ruff linter
make typecheck     # mypy strict mode
make test          # unit tests (no Docker/Ollama required)
make test-integration  # full end-to-end (requires Docker + Ollama)
```

---

## Exit codes

| Code | Meaning |
|------|---------|
| `0` | All tasks completed successfully |
| `1` | One or more tasks failed or were skipped |
| `2` | Startup / configuration error (session never began) |

---

## Trajectory logs

After each session, action trajectories are written to `trajectories/`.
These contain a timestamped log of every screenshot, action, and agent
decision — useful for debugging why a task failed.

```
trajectories/
└── 2026-01-28T14:32:00/
    ├── step_001_screenshot.png
    ├── step_001_action.json
    └── ...
```
