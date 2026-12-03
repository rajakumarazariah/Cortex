# harness-chat

A full-stack, Claude-themed AI chat and code-execution platform built on an explicit LangGraph `StateGraph` agent harness, FastAPI Server-Sent Events (SSE), Neon Postgres persistence, low-latency Gemini Decisions routing, cross-provider failover, and isolated per-user Docker sandboxes.

Instead of wrapping an opaque prebuilt agent, every node, conditional edge, rate limiter, retry budget, context boundary, and sandbox constraint is implemented explicitly and inspectable end to end.

## Architecture & Agent Graph

```mermaid
flowchart TD
    START([START]) --> router[router]
    router --> agent[agent]
    agent -->|tools| tools[tools]
    agent -->|repair| repair[repair]
    agent -->|stop| stop[stop]
    agent -->|summarize| summarize[summarize]
    agent -->|busy_end| END([END])
    tools --> agent
    repair --> agent
    stop --> END
    summarize --> END
```

### Project Layout

| Path | Responsibility |
| :--- | :--- |
| `app/main.py` | FastAPI lifespan (`AsyncPostgresSaver`, `AsyncPostgresStore`), `/conversations`, `/chat/{conversation_id}` SSE stream, `/usage`, `/traces`, `/health`, and static UI mount. |
| `app/config.py` | Typed `Settings` loader with startup validation for required environment variables and tunables. |
| `app/router.py` | `gemini-decision-1` confidence-based classifier (`simple` / `tools` / `hard`), 128-entry LRU cache, and timeout/error fallback to `DEFAULT_PROVIDER`. |
| `app/agent/state.py` | `AgentState` `TypedDict` separating persisted thread state (`messages`, `summary`) from per-turn fields (`steps`, `deadline`, `stop_reason`, `tokens`, `failover_used`). |
| `app/agent/graph.py` | Compiles `StateGraph(AgentState)` with `router`, `agent`, `ToolNode(handle_tool_errors=True)`, `repair`, `stop`, and `summarize`. |
| `app/agent/nodes.py` | Implements `router_node`, `agent_node`, `after_agent`, `repair_node`, `stop_node`, and `summarize_node`. |
| `app/agent/models.py` | `SlidingWindowRateLimiter`, retry/backoff (`_invoke_with_retry`), single-hop `groq` ↔ `gemini` failover (`call_model`), summary model calls, and `ContextVar` BYO key resolution. |
| `app/agent/tools.py` | `run_python`, `run_shell`, `save_memory` (`InjectedStore`), and `load_skill` with `MAX_TOOL_OUTPUT_CHARS` truncation. |
| `app/sandbox/docker_sandbox.py` | Lazy per-user container lifecycle (`hc-<user_id>`), resource caps, timeout process cleanup, and 10-minute idle container eviction. |
| `app/skills.py` & `skills/*/SKILL.md` | Indexes `name`/`description` YAML frontmatter at import time and loads full instructions (`code-runner`, `data-analysis`, `debugging-python`) on demand. |
| `app/auth.py`, `app/db.py`, `app/usage.py` | Argon2 password hashing, HS256 JWT auth, Neon-compatible `AsyncConnectionPool`, run tracing, and per-user rate/concurrency/daily quotas. |
| `app/static/index.html` | Single-page chat UI with light/dark theme, model selector (`auto`/`groq`/`gemini`), BYO API key headers, live tool trace display, and usage/traces panels. |
| `evals/` | Deterministic 12-task benchmark suite (`tasks.json`), resumable runner (`run_evals.py`), raw JSONL logs (`results.jsonl`), and Markdown report (`results.md`). |

## Harness Techniques Map

| Harness Technique | Implementation | What It Does |
| :--- | :--- | :--- |
| **Confidence-based routing** | `app/router.py`, `app/agent/nodes.py` | Classifies prompts via Gemini Decisions API (`gemini-decision-1`) into `simple`, `tools`, or `hard`, caching normalized prompts in an LRU cache (128 entries) and failing open below `ROUTER_MIN_CONFIDENCE` or `ROUTER_TIMEOUT_S`. |
| **Step / time / repeat limits** | `app/agent/nodes.py`, `app/config.py` | Caps agent turns at `MAX_STEPS`, enforces a wall-clock `RUN_TIMEOUT_S` deadline, and halts via `stop_node` after 3 identical `(tool, args)` calls in one turn while closing dangling tool calls cleanly. |
| **Sliding-window rate limiting** | `app/agent/models.py`, `app/config.py` | Enforces a rolling 60-second `RPM_LIMIT` per provider (`groq`, `gemini`) with `SlidingWindowRateLimiter` (no cold-start penalty) and a separate `router_limiter` (120 RPM default). |
| **Retry & cross-provider failover** | `app/agent/models.py` | Disables hidden SDK retries (`max_retries=0/1`), retries transient `429`/`5xx`/timeout/`tool_use_failed` errors up to `LLM_RETRIES`, and fails over once between `groq` and `gemini` before surfacing `ModelBusy`. |
| **Tool-call self-repair** | `app/agent/nodes.py`, `app/agent/graph.py` | Routes `invalid_tool_calls` (malformed JSON arguments) to `repair_node`, returning corrective `ToolMessage`s so the model can retry with valid schema arguments. |
| **Sandbox isolation** | `app/sandbox/docker_sandbox.py`, `app/sandbox/Dockerfile` | Runs `run_python` and `run_shell` per user in a `--network none`, `--read-only`, `--cpus 0.5`, `--memory 256m`, `--pids-limit 64`, UID `1000` container with a `64m` `/workspace` tmpfs and `pandas`/`numpy`/`matplotlib`. |
| **Trimming & rolling summarization** | `app/agent/nodes.py`, `app/agent/models.py` | Bounds prompt history to `CONTEXT_MAX_TOKENS` via `trim_messages(..., strategy="last", start_on="human")` and compresses older turns into `state["summary"]` once thread tokens pass `SUMMARY_TRIGGER_TOKENS`, pruning old messages with `RemoveMessage`. |
| **Cross-thread memory & lazy skills** | `app/agent/tools.py`, `app/skills.py` | Persists durable facts under `("memories", user_id)` in `AsyncPostgresStore` (fetching top 10 per turn) and keeps system prompts compact by loading full `SKILL.md` bodies only on `load_skill`. |
| **Per-user quotas & BYO keys** | `app/usage.py`, `app/main.py`, `app/agent/models.py` | Enforces `USER_RUNS_PER_MIN`, `USER_MAX_CONCURRENT_RUNS`, and Postgres-backed `USER_DAILY_LLM_CALLS`; BYO `X-Groq-Key` / `X-Gemini-Key` headers flow through a `ContextVar` (`request_keys`) so keys are never serialized to checkpoints or logs. |
| **SSE streaming & run tracing** | `app/main.py`, `app/db.py` | Streams `route`, `text`, `tool_call`, `tool_result`, `busy`, `error`, and `done` SSE events and persists structured traces (`provider`, `route`, `route_confidence`, `steps`, `stop_reason`, `failover`, `latency_ms`, `tokens`, `trace`) to Postgres `runs`. |

## Evals & Results

Run the benchmark suite across `groq`, `gemini`, and `auto` routing (resumable via `evals/results.jsonl`, outputting `evals/results.md`):

```bash
python -m evals.run_evals --providers groq gemini auto --limit 12
```

Each `(provider, task)` pair runs in a fresh `thread_id` backed by `InMemorySaver` and `InMemoryStore` with active provider `SlidingWindowRateLimiter`s across 12 tasks:
- **Simple Q&A (`simple_1`–`simple_4`)**: factual answers expecting no tool calls.
- **Single-step computation (`tools_1`–`tools_5`)**: prime sums, sum of cubes, dot product, Fibonacci `F(40)`, and NumPy standard deviation inside the Docker sandbox.
- **Multi-step file workflows (`hard_1`–`hard_3`)**: writing CSV/JSON/text files under `/workspace` and reading/transforming them in subsequent steps with `pandas` and Python.

### Recorded Results (`evals/results.md` & `evals/results.jsonl`)

| Mode | Pass Rate | Avg Latency (ms) | Median Latency (ms) | Avg Steps | Failovers | Busy Count | Total Tokens | Router Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `groq` | 12/12 (100%) | 2526 | 2126.5 | 2.42 | 0 | 3 | 27,467 | n/a |
| `gemini` | 12/12 (100%) | 2000 | 1951.0 | 2.42 | 0 | 2 | 28,133 | n/a |
| `auto` | 12/12 (100%) | 2773 | 2849.0 | 2.42 | 5 | 1 | 27,353 | 12/12 (100%) |
| **Overall (36 runs)** | **36/36 (100%)** | **2433** | **2050.0** | **2.42** | **5** | **6** | **82,953** | **12/12 (100%)** |

Key observations from `evals/results.jsonl`:
- **Zero failures across all modes:** All 36 runs completed with `stop_reason="done"` and passed regex verification.
- **Perfect classification:** In `auto` mode, `gemini-decision-1` classified all 12 prompts accurately (`4/4` `simple` → `groq`, `5/5` `tools` → `gemini`, `3/3` `hard` → `gemini`).
- **Resilient failover under contention:** During `auto` mode, 5 tool/hard tasks (`tools_1`, `tools_2`, `hard_1`, `hard_2`, `hard_3`) automatically failed over from `gemini` to `groq` and completed cleanly, cutting busy retries down to `1` (vs. `3` for `groq`-only and `2` for `gemini`-only).

## Local Setup & Run

1. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Set DATABASE_URL, JWT_SECRET, GEMINI_API_KEY, GROQ_API_KEY, and model names
   ```
2. **Install Python dependencies (Python 3.12):**
   ```bash
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Build the isolated sandbox image:**
   ```bash
   docker build -t harness-sandbox app/sandbox
   ```
4. **Start the server (single worker required):**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
   *(On Windows, `python -m app.main` automatically configures `WindowsSelectorEventLoopPolicy` required by `psycopg` async pools.)*
5. **Use the app & run evals:**
   - Open `http://localhost:8000` to register/sign in and chat.
   - Run `python -m evals.run_evals --providers groq gemini auto --limit 12` to reproduce `evals/results.jsonl` and `evals/results.md`.

## Deployment Notes & Limitations

- **Neon Postgres pooling:** `app/db.py` sets `prepare_threshold=None` for PgBouncer compatibility and closes idle connections after 5 minutes (`_POOL_MAX_IDLE_S = 300.0`) so Neon compute scales to zero.
- **Single-worker state:** `SlidingWindowRateLimiter`, per-user burst/concurrency trackers (`app/usage.py`), the active sandbox registry, and the router LRU cache live in process memory; deploy with `--workers 1` and `1` replica unless moved to Redis.
- **PaaS without Docker socket:** Platforms without `/var/run/docker.sock` should set `ENABLE_SANDBOX=false` (the agent automatically omits `run_python` and `run_shell` while keeping chat, routing, skills, and memory active).
- **Node-level streaming & approximate token counting:** `graph.astream(..., stream_mode="updates")` emits per-node updates rather than token-by-token deltas, and context trimming uses `count_tokens_approximately`.

## Resume Bullets

- Accomplished **100% end-to-end task reliability (36/36 runs passing)** across Q&A, Python execution, and multi-step file workflows as measured by a **2,050 ms median latency (2,433 ms average)** and **2.42 average steps per task** in `evals/results.md` and `evals/results.jsonl`, by architecting an explicit LangGraph `StateGraph` harness (`router → agent → tools/repair/stop/summarize`) with `MAX_STEPS`/wall-clock/repeat-call guardrails, malformed tool-call self-repair, and Neon Postgres checkpointing (`AsyncPostgresSaver`) and cross-thread memory (`AsyncPostgresStore`).
- Accomplished **zero failed runs under free-tier rate-limit contention and 100% prompt-tier routing accuracy (12/12)** as measured by **5/5 automatic cross-provider failovers** completing with `stop_reason="done"` and a **50%–67% reduction in busy stalls** (1 busy retry in `auto` vs. 2 in `gemini` and 3 in `groq`), by integrating Gemini Decisions API classification (`gemini-decision-1`) with a 128-entry LRU cache, rolling 60-second `SlidingWindowRateLimiter`s, and automatic Groq ↔ Gemini failover.
- Accomplished **safe multi-user sandboxed code execution and bounded-context streaming** as measured by **100% completion across all 24 tool-use and multi-step file benchmarks** (`tools_1–5`, `hard_1–3`, averaging **27,353–28,133 tokens** per 12-task suite), by building a FastAPI SSE platform with Argon2/HS256 JWT auth, `ContextVar`-isolated BYO API keys, lazy-loaded `SKILL.md` prompts, rolling `RemoveMessage` summarization, and `--network none` `--read-only` per-user Docker containers (`256m` RAM, `0.5` CPU, `64` PIDs).
