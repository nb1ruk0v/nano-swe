# nano-swe

A minimal software-engineering agent: a bash REPL loop wrapped around an LLM.
The model is given a task, thinks step by step, and drives a real shell — one
command per step — until it declares the task `DONE`.

The project targets local, OpenAI-compatible endpoints (e.g. [Ollama](https://ollama.com/))
and doubles as a benchmark harness for measuring how much a thin agent scaffold
adds on top of a raw model. See [BENCHMARKS.md](BENCHMARKS.md) for tracked results.

## How it works

```
task ──► LLM ──► ```bash …``` ──► shell ──► exit code + stdout + stderr ──┐
          ▲                                                               │
          └───────────────────── observation fed back ───────────────────┘
                         (repeat until the model replies "DONE")
```

- The system prompt (`src/agent.py`) constrains the model to reply with **exactly
  one** ` ```bash … ``` ` block per step, or the single word `DONE` when finished.
- Each command runs via `subprocess.run(shell=True, timeout=60)` and the
  `exit code / stdout / stderr` are appended to the conversation as the next
  observation.
- The loop stops on `DONE` or after `max_steps` (default 50).

## Project layout

| Path | Purpose |
|------|---------|
| `src/agent.py` | The agent loop and system prompt |
| `src/environment.py` | Extracts the bash block and executes it |
| `src/model.py` | `make_chat` — an OpenAI-compatible chat closure |
| `src/main.py` | Entry point: builds the client from env and runs a task |
| `bench/run_agent_humaneval.py` | Run the agent over HumanEval (EvalPlus scoring) |
| `bench/run_agent_polyglot.py` | Run the agent over the aider polyglot set |
| `BENCHMARKS.md` | Progress tracker (Level 0 → Level 2) |

## Requirements

- Python ≥ 3.14
- [uv](https://docs.astral.sh/uv/) for dependency management
- An OpenAI-compatible endpoint (Ollama by default)

## Setup

```bash
uv sync
cp .env.example .env   # then edit: point OPENAI_BASE_URL at your endpoint, set MODEL_NAME
```

Configuration is read from `.env`:

| Variable | Meaning |
|----------|---------|
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint (default `http://localhost:11434/v1`) |
| `OPENAI_API_KEY` | API key; any placeholder for Ollama, a real key for api.openai.com |
| `MODEL_NAME` | Model tag to run |

## Usage

```bash
.venv/bin/python src/main.py
```

`main.py` runs a demo task hardcoded near the bottom of the file — edit the
`agent.run(command=...)` call to point the agent at your own task.

### Benchmarks

```bash
# HumanEval (writes solutions, then score with EvalPlus)
.venv/bin/python bench/run_agent_humaneval.py --model <model>

# aider polyglot (Python subset)
.venv/bin/python bench/run_agent_polyglot.py --model <model>
```

Both harnesses accept `--base-url` (defaults to `OPENAI_BASE_URL`). See
`BENCHMARKS.md` for the methodology and recorded numbers.

## ⚠️ Safety

The agent executes **model-generated shell commands directly on your machine**
(`shell=True`, 60 s timeout, no sandbox). Run it in a throwaway directory,
VM, or container — never against anything you care about. Docker isolation for
the SWE-bench harness is planned (Level 2).
