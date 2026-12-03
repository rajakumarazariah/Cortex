from dataclasses import dataclass, field
import os

from dotenv import load_dotenv

load_dotenv()

_REQUIRED_VARS: tuple[str, ...] = (
    "DATABASE_URL",
    "JWT_SECRET",
    "ROUTER_MODEL",
    "GEMINI_CHAT_MODEL",
    "GROQ_CHAT_MODEL",
    "SUMMARY_MODEL",
)


def _get_optional(name: str) -> str | None:
    raw = os.getenv(name, "").strip()
    return raw or None


def _get_str(name: str, default: str) -> str:
    raw = os.getenv(name, "").strip()
    return raw or default


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"Invalid integer for {name}: {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"Invalid float for {name}: {raw!r}") from exc


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"Invalid boolean for {name}: {raw!r}")


@dataclass(frozen=True, slots=True)
class Settings:
    # Provider API keys (optional; users can bring their own per request via ContextVar)
    gemini_api_key: str | None = field(repr=False)
    groq_api_key: str | None = field(repr=False)

    # Database & auth
    database_url: str = field(repr=False)
    jwt_secret: str = field(repr=False)
    # Caps JWT lifetime so leaked tokens expire automatically
    jwt_expire_minutes: int
    signup_code: str | None = field(repr=False)

    # Models
    router_model: str
    gemini_chat_model: str
    groq_chat_model: str
    summary_provider: str
    summary_model: str

    # Routing policy
    default_provider: str
    route_simple: str
    route_tools: str
    route_hard: str
    # Falls back to default_provider when router confidence is below this threshold
    router_min_confidence: float
    # Bounds router latency so classification never stalls a chat turn
    router_timeout_s: float

    # Provider rate limiting & retries
    # Caps requests per minute below the 5 RPM free-tier ceiling to avoid 429s
    rpm_limit: int
    # Caps wait time for a rate-limit token before failing over or raising ModelBusy
    rate_wait_max_s: float
    # Limits transient retries so unhealthy providers fail over quickly
    llm_retries: int
    # Prevents a hung upstream model request from holding a slot indefinitely
    llm_timeout_s: float

    # Agent harness guardrails
    # Bounds agent-to-tool loop iterations to prevent runaway tool cycles
    max_steps: int
    # Hard wall-clock cap for an entire graph run
    run_timeout_s: float
    # Truncates oversized tool outputs before appending them to graph state
    max_tool_output_chars: int

    # Context window & summarization
    # Hard token budget for prompt context sent to the model
    context_max_tokens: int
    # Triggers rolling summarization before context reaches the hard budget
    summary_trigger_tokens: int
    # Keeps recent messages verbatim after summarizing older turns
    keep_last_messages: int

    # Per-user quotas
    # Limits per-user burst rate so one user cannot exhaust shared RPM
    user_runs_per_min: int
    # Caps daily LLM calls per user to protect free-tier quotas
    user_daily_llm_calls: int
    # Prevents one user from running parallel streams that starve others
    user_max_concurrent_runs: int

    # Docker sandbox
    enable_sandbox: bool
    sandbox_image: str
    # Kills runaway or infinite-loop code inside the sandbox container
    sandbox_timeout_s: float


def _load_settings() -> Settings:
    missing = [name for name in _REQUIRED_VARS if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(
            "Missing required environment variable(s): "
            f"{', '.join(missing)}. Check your .env file."
        )

    return Settings(
        gemini_api_key=_get_optional("GEMINI_API_KEY"),
        groq_api_key=_get_optional("GROQ_API_KEY"),
        database_url=os.environ["DATABASE_URL"].strip(),
        jwt_secret=os.environ["JWT_SECRET"].strip(),
        jwt_expire_minutes=_get_int("JWT_EXPIRE_MINUTES", 1440),
        signup_code=_get_optional("SIGNUP_CODE"),
        router_model=os.environ["ROUTER_MODEL"].strip(),
        gemini_chat_model=os.environ["GEMINI_CHAT_MODEL"].strip(),
        groq_chat_model=os.environ["GROQ_CHAT_MODEL"].strip(),
        summary_provider=_get_str("SUMMARY_PROVIDER", "groq"),
        summary_model=os.environ["SUMMARY_MODEL"].strip(),
        default_provider=_get_str("DEFAULT_PROVIDER", "groq"),
        route_simple=_get_str("ROUTE_SIMPLE", "groq"),
        route_tools=_get_str("ROUTE_TOOLS", "gemini"),
        route_hard=_get_str("ROUTE_HARD", "gemini"),
        router_min_confidence=_get_float("ROUTER_MIN_CONFIDENCE", 0.6),
        router_timeout_s=_get_float("ROUTER_TIMEOUT_S", 3.0),
        rpm_limit=_get_int("RPM_LIMIT", 4),
        rate_wait_max_s=_get_float("RATE_WAIT_MAX_S", 15.0),
        llm_retries=_get_int("LLM_RETRIES", 2),
        llm_timeout_s=_get_float("LLM_TIMEOUT_S", 30.0),
        max_steps=_get_int("MAX_STEPS", 5),
        run_timeout_s=_get_float("RUN_TIMEOUT_S", 90.0),
        max_tool_output_chars=_get_int("MAX_TOOL_OUTPUT_CHARS", 2000),
        context_max_tokens=_get_int("CONTEXT_MAX_TOKENS", 6000),
        summary_trigger_tokens=_get_int("SUMMARY_TRIGGER_TOKENS", 4000),
        keep_last_messages=_get_int("KEEP_LAST_MESSAGES", 6),
        user_runs_per_min=_get_int("USER_RUNS_PER_MIN", 2),
        user_daily_llm_calls=_get_int("USER_DAILY_LLM_CALLS", 40),
        user_max_concurrent_runs=_get_int("USER_MAX_CONCURRENT_RUNS", 1),
        enable_sandbox=_get_bool("ENABLE_SANDBOX", True),
        sandbox_image=_get_str("SANDBOX_IMAGE", "harness-sandbox"),
        sandbox_timeout_s=_get_float("SANDBOX_TIMEOUT_S", 10.0),
    )


settings = _load_settings()