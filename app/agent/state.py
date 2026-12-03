# app/agent/state.py
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

ModelChoice = Literal["auto", "groq", "gemini"]


class AgentState(TypedDict):
    """Explicit LangGraph state persisted by AsyncPostgresSaver per conversation thread.

    Security: Never store BYO API keys in AgentState — checkpointers serialize this
    state to Neon Postgres. Pass per-request keys via a ContextVar instead.
    """

    # --- Persisted across turns (do NOT overwrite in main.py) ---

    # Appends new messages and merges updates by ID via add_messages instead of replacing history
    messages: Annotated[list[AnyMessage], add_messages]
    # Rolling summary of older turns so long threads stay within CONTEXT_MAX_TOKENS
    summary: str

    # --- Reset by main.py at the start of every turn ---

    # User's model selector ("auto", "groq", or "gemini") for the current turn
    model_choice: ModelChoice
    # Active LLM provider chosen by the router or failover for this turn
    provider: str
    # Router decision metadata (label, confidence, fallback info) saved to the runs trace
    route: dict[str, Any]
    # Agent-to-tool loop counter bounded by MAX_STEPS to stop runaway tool cycles
    steps: int
    # Wall-clock cutoff (time.time() + settings.run_timeout_s) in epoch seconds for this turn
    deadline: float
    # Guardrail or error stop reason (e.g. "max_steps", "timeout"), or None on normal finish
    stop_reason: str | None
    # Records whether this turn fell back to the secondary provider after an error or rate limit
    failover_used: bool
    # Token total accumulated across LLM calls in this turn for usage_daily and runs logging
    tokens: int