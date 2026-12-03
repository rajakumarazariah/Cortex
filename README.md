# harness-chat

A Claude-like full-stack AI chat application backed by an explicit LangGraph `StateGraph` agent harness with low-latency routing, multi-provider failover, and isolated Docker code execution.  
Built from primitives (`StateGraph`, `ToolNode`, checkpointers, `BaseStore`) instead of opaque prebuilt agents so every guardrail, retry, and context boundary is inspectable.

## Agent Graph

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

## Harness Techniques Map

| Harness Technique | Implementation | What It Does |
| :--- | :--- | :--- |
| **Step / time / repeat limits** | `app/agent/nodes.py`, `app/config.py` | Caps agent turns at `MAX_STEPS`, enforces a wall-clock `RUN_TIMEOUT_S` deadline, and halts after 3 identical `(tool, args)` calls in one turn via `stop_node`. |
| **Rate limiting** | `app/agent/models.py`, `app/router.py`, `app/config.py` | Enforces `RPM_LIMIT` (4 RPM) per provider and router using `InMemoryRateLimiter` with non-blocking polling up to `RATE_WAIT_MAX_S`. |
| **Retry** | `app/agent/models.py`, `app/config.py` | Wraps model runnables in `.with_retry(...)` up to `LLM_RETRIES` for transient `429`, `5xx`, and timeout/connection errors while disabling SDK-level double retries. |
| **Failover** | `app/agent/models.py`, `app/agent/nodes.py` | Fails over once from `groq` to `gemini` (or vice versa) when the primary provider is rate-limited or errors out, surfacing `ModelBusy` if both are saturated. |
| **Tool-call repair** | `app/agent/nodes.py`, `app/agent/graph.py` | Converts `invalid_tool_calls` (malformed JSON args) into corrective `ToolMessage`s in `repair_node` so the model can self-correct on the next step. |
| **Sandbox isolation** | `app/sandbox/docker_sandbox.py`, `app/sandbox/Dockerfile`, `app/agent/tools.py` | Runs Python and shell commands per user in a `--network none`, `--read-only`, `--cpus 0.5`, `--memory 256m`, `--pids-limit 64` container with a `64m` `/workspace` tmpfs. |
| **Trimming** | `app/agent/nodes.py`, `app/config.py` | Bounds prompt history to `CONTEXT_MAX_TOKENS` using `trim_messages(..., strategy="last", start_on="human")` before every model call. |
| **Summarization** | `app/agent/nodes.py`, `app/agent/models.py`, `app/config.py` | Compresses older turns into `state["summary"]` via a fast summary model once history crosses `SUMMARY_TRIGGER_TOKENS`, pruning old messages with `RemoveMessage`. |
| **Skills** | `app/skills.py`, `app/agent/tools.py`, `skills/*/SKILL.md` | Indexes only YAML frontmatter (`name`, `description`) into the system prompt at startup and lazily loads full Markdown instructions on `load_skill`. |
| **Per-user quotas** | `app/usage.py`, `app/db.py`, `app/main.py` | Enforces sliding-window `USER_RUNS_PER_MIN`, `USER_MAX_CONCURRENT_RUNS`, and Postgres-backed `USER_DAILY_LLM_CALLS` (bypassed when BYO keys are supplied). |
| **Tracing** | `app/main.py`, `app/db.py`, `app/static/index.html` | Streams SSE node updates (`route`, `text`, `tool_call`, `tool_result`, `done`) and persists structured run metadata and event traces to Neon Postgres (`runs`). |
| **Evals** | `evals/tasks.json`, `evals/run_evals.py` | Benchmarks `groq`, `gemini`, and `auto` across 12 deterministic Q&A, code-execution, and multi-step file tasks with resumable `results.jsonl` and `results.md` output. |

## Evals & Results

Run the benchmark suite across providers and `auto` routing (resumable via `evals/results.jsonl`):

```bash
python -m evals.run_evals --providers groq gemini auto --limit 12
```

Each `(provider, task)` run uses `InMemorySaver`, `InMemoryStore`, a fresh `thread_id`, and active provider RPM limiters while recording regex pass/fail, agent steps, end-to-end latency, `stop_reason`, failover usage, busy retries, and router classification accuracy (`route == task["type"]`).

| Mode | Pass Rate | Avg Latency (ms) | Avg Steps | Failovers | Busy Count | Router Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `groq` | — / 12 | — | — | — | — | n/a |
| `gemini` | — / 12 | — | — | — | — | n/a |
| `auto` | — / 12 | — | — | — | — | — / 12 |

*(Populate from `evals/results.md` after running the suite against your `.env` keys.)*

## What I Learned (LangChain & LangGraph Concepts)

- **`StateGraph`, `TypedDict`, and `add_messages` (`app/agent/state.py`, `app/agent/graph.py`):** Separating persistent fields (`messages`, `summary`) from per-turn fields (`steps`, `deadline`, `stop_reason`) lets `main.py` reset turn guardrails on every request without wiping checkpointed history.
- **Explicit Nodes & Conditional Edges (`app/agent/nodes.py`, `app/agent/graph.py`):** Writing `after_agent` as a pure routing function makes control flow deterministic—separating normal tool execution (`tools`), malformed JSON recovery (`repair`), guardrail halts (`stop`), and history compression (`summarize`).
- **`ToolNode(handle_tool_errors=True)` (`app/agent/graph.py`, `app/agent/tools.py`):** Returning tool exceptions as `ToolMessage`s keeps the message sequence valid (`AIMessage` with `tool_calls` followed by matching `ToolMessage` IDs) so the model can recover instead of crashing the graph.
- **Checkpointers & `RemoveMessage` (`app/main.py`, `app/agent/nodes.py`, `evals/run_evals.py`):** Swapping `AsyncPostgresSaver` in production for `InMemorySaver` in evals requires zero graph changes, while `RemoveMessage` deletes summarized messages cleanly from persisted state.
- **Cross-Thread `BaseStore` + `InjectedStore` (`app/main.py`, `app/agent/tools.py`, `app/agent/nodes.py`):** Storing long-term facts under `("memories", user_id)` in `AsyncPostgresStore` keeps user preferences persistent across conversations without bloating individual thread checkpoints.
- **`trim_messages` & Token Budgeting (`app/agent/nodes.py`):** Using `start_on="human"` prevents orphaned `ToolMessage`s at the start of the trimmed context window, which would otherwise trigger provider schema errors.
- **Runnables, Rate Limiters & `ContextVar` Security (`app/agent/models.py`, `app/main.py`):** Composing `model.bind_tools(...).with_retry(...)` with `InMemoryRateLimiter` centralizes resilience, while passing BYO API keys through a `ContextVar` ensures user keys are never serialized into Postgres checkpoints or logs.

## Local Run Steps

1. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Fill in DATABASE_URL, JWT_SECRET, GEMINI_API_KEY, GROQ_API_KEY, and model names
   ```
2. **Install Python dependencies:**
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Build the isolated sandbox image:**
   ```bash
   docker build -t harness-sandbox app/sandbox
   ```
4. **Start the server (must use `--workers 1`):**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
5. **Open the UI and run evals:**
   - Visit `http://localhost:8000` to sign up and chat.
   - Run `python -m evals.run_evals --providers groq gemini auto --limit 12` to generate `evals/results.md`.

## Free Deployment Notes

- **Database (Neon Postgres free tier):** `app/db.py` sets `prepare_threshold=None` to avoid prepared-statement errors behind Neon's PgBouncer pooler and closes idle connections after 5 minutes (`_POOL_MAX_IDLE_S = 300`) so compute scales to zero cleanly.
- **App Hosting (Render / Railway / Fly.io free or starter tier):** Deploy the root `Dockerfile` with `--workers 1` and `1` replica so in-memory rate limiters and concurrency slots remain accurate.
- **Sandbox on PaaS:** Hosts without `/var/run/docker.sock` access cannot spawn sibling Docker containers—set `ENABLE_SANDBOX=false` in production (the agent automatically omits `run_python` and `run_shell` while keeping chat, routing, skills, and memory active).
- **Free-Tier LLM Quotas:** With `RPM_LIMIT=4`, shared server keys stay just under 5 RPM ceilings; users can paste their own `X-Groq-Key` or `X-Gemini-Key` in the sidebar to bypass shared server rate limits and daily quotas.

## Honest Limitations

- **Single-worker state:** Rate limiters (`InMemoryRateLimiter`), per-user concurrency/minute counters, and the router LRU cache live in process memory; scaling horizontally requires moving them to Redis.
- **Node-level SSE updates:** `graph.astream(..., stream_mode="updates")` emits complete assistant messages per step rather than token-by-token deltas (`astream_events`).
- **Approximate token counting:** `count_tokens_approximately` estimates tokens heuristically rather than using provider-specific tokenizers.
- **Docker socket dependency:** Enabling `ENABLE_SANDBOX=true` requires Docker CLI access on the host, which is unsupported on standard serverless platforms.
- **Sequential slot polling & regex evals:** `_acquire_slot` polls providers sequentially every second, and `evals/run_evals.py` grades responses via regex rather than AST/artifact assertions.

## Resume Bullet

- Built **harness-chat**, a full-stack multi-provider AI agent platform using **LangGraph (`StateGraph`, `AsyncPostgresSaver`, `AsyncPostgresStore`)**, **FastAPI (SSE)**, and **Docker** with confidence-based routing, `4 RPM` token-bucket rate limiting, automatic cross-provider failover, malformed tool-call self-repair, and rolling context summarization—achieving **[__]%** task pass rate across **[__]** sandboxed benchmarks at **[__] ms** median latency and **[__]%** routing accuracy.