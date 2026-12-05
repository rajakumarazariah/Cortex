# app/agent/models.py
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextvars import ContextVar
import json
import logging
import math
import random
import time
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import SecretStr

from app.config import settings

logger = logging.getLogger(__name__)

_PROVIDERS: tuple[str, str] = ("groq", "gemini")
# Rolling 60-second window for strict RPM enforcement without token-bucket bursts or cold starts
_WINDOW_SECONDS = 60.0
# Dedicated default RPM cap for gemini-decision-1 (200 RPM free tier); overridden if config adds router_rpm_limit
_DEFAULT_ROUTER_RPM_LIMIT = 120
# Bounds backoff between transient 5xx/timeout retries so failover stays responsive
_MAX_RETRY_BACKOFF_S = 4.0

# Holds per-request BYO API keys {"groq": ..., "gemini": ...}; callers must .set({...}) per request
request_keys: ContextVar[dict[str, str]] = ContextVar("request_keys", default={})

# Caches static server-key clients to reuse httpx pools; BYO-key clients are never cached
_server_model_cache: dict[tuple[str, str, bool], BaseChatModel] = {}


class ModelBusy(Exception):
    """Raised when provider rate limits prevent serving a request within RATE_WAIT_MAX_S."""

    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after_s = retry_after_s


class LLMError(Exception):
    """Raised when an LLM call fails after retries and failover."""


class SlidingWindowRateLimiter:
    """Enforces at most rpm_limit calls in any rolling 60-second window with no cold-start penalty."""

    def __init__(self, rpm_limit: int) -> None:
        self._limit = max(1, rpm_limit)
        self._timestamps: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - _WINDOW_SECONDS
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def acquire(self, *, blocking: bool = False) -> bool:
        now = time.monotonic()
        self._prune(now)
        if len(self._timestamps) >= self._limit:
            return False
        self._timestamps.append(now)
        return True

    def wait_seconds(self) -> float:
        now = time.monotonic()
        self._prune(now)
        if len(self._timestamps) < self._limit:
            return 0.0
        return max(0.0, _WINDOW_SECONDS - (now - self._timestamps[0]))

    def retry_after_s(self) -> int:
        return max(1, math.ceil(self.wait_seconds()))


# Enforces per-provider RPM ceilings in memory across the single uvicorn worker
_provider_limiters: dict[str, SlidingWindowRateLimiter] = {
    "groq": SlidingWindowRateLimiter(settings.rpm_limit),
    "gemini": SlidingWindowRateLimiter(settings.rpm_limit),
}

# Gives the Gemini Decisions router its own higher RPM ceiling separate from chat RPM_LIMIT
router_limiter = SlidingWindowRateLimiter(
    int(getattr(settings, "router_rpm_limit", _DEFAULT_ROUTER_RPM_LIMIT))
)


def _other_provider(provider: str) -> str:
    return "gemini" if provider == "groq" else "groq"


def _chat_model_name(provider: str) -> str:
    return settings.groq_chat_model if provider == "groq" else settings.gemini_chat_model


def _resolve_api_key(provider: str) -> tuple[str | None, bool]:
    """Return (api_key, used_server_key); BYO keys in ContextVar take priority over server keys."""
    byo = (request_keys.get().get(provider) or "").strip()
    if byo:
        return byo, False

    server = settings.groq_api_key if provider == "groq" else settings.gemini_api_key
    if server:
        return server, True

    return None, False


def _build_chat_model(
    provider: str,
    model_name: str,
    api_key: str,
    *,
    used_server_key: bool = False,
    use_sdk_retries: bool = False,
) -> BaseChatModel:
    """Return a cached server-key client or a fresh ephemeral BYO-key client."""
    cache_key = (provider, model_name, use_sdk_retries)
    if used_server_key and cache_key in _server_model_cache:
        return _server_model_cache[cache_key]

    secret_key = SecretStr(api_key)
    if provider == "groq":
        # Disables SDK retries during call_model so rate-limited retries stay under our control
        sdk_retries = settings.llm_retries if use_sdk_retries else 0
        client: BaseChatModel = ChatGroq(
            model=model_name,
            api_key=secret_key,
            timeout=settings.llm_timeout_s,
            max_retries=sdk_retries,
        )
    elif provider == "gemini":
        # In langchain-google-genai v4+, max_retries counts total attempts (1 = no SDK retries)
        sdk_attempts = (settings.llm_retries + 1) if use_sdk_retries else 1
        client = ChatGoogleGenerativeAI(
            model=model_name,
            api_key=secret_key,
            timeout=settings.llm_timeout_s,
            max_retries=sdk_attempts,
        )
    else:
        raise LLMError(f"Unsupported provider: {provider!r}")

    if used_server_key:
        _server_model_cache[cache_key] = client
    return client


def build_summary_model() -> BaseChatModel:
    """Build the fast summary chat model (kept for backward compatibility)."""
    provider = settings.summary_provider
    if provider not in _PROVIDERS:
        raise LLMError(f"Unsupported summary provider: {provider!r}")

    api_key, used_server_key = _resolve_api_key(provider)
    if not api_key:
        raise LLMError(f"No API key configured for summary provider '{provider}'.")

    return _build_chat_model(
        provider,
        settings.summary_model,
        api_key,
        used_server_key=used_server_key,
        use_sdk_retries=False,
    )


async def call_summary_model(messages: Sequence[BaseMessage]) -> AIMessage | None:
    """Invoke the summary model without exceeding shared RPM_LIMIT; returns None if busy."""
    provider = settings.summary_provider
    if provider not in _PROVIDERS:
        raise LLMError(f"Unsupported summary provider: {provider!r}")

    api_key, used_server_key = _resolve_api_key(provider)
    if not api_key:
        raise LLMError(f"No API key configured for summary provider '{provider}'.")

    # Skips optional summarization instead of burning or exceeding shared free-tier RPM
    if used_server_key and not _provider_limiters[provider].acquire(blocking=False):
        logger.warning("Skipping summarization: %s rate limit reached", provider)
        return None

    model = _build_chat_model(
        provider,
        settings.summary_model,
        api_key,
        used_server_key=used_server_key,
        use_sdk_retries=False,
    )
    result = await asyncio.wait_for(
        model.ainvoke(list(messages)),
        timeout=settings.llm_timeout_s,
    )
    return result if isinstance(result, AIMessage) else None


def _iter_error_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _extract_status_code(exc: BaseException) -> int | None:
    for err in _iter_error_chain(exc):
        for attr in ("status_code", "code"):
            value = getattr(err, attr, None)
            if isinstance(value, int):
                return value
        response = getattr(err, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _is_rate_limit_error(exc: BaseException) -> bool:
    if _extract_status_code(exc) == 429:
        return True
    return any(
        "ratelimit" in type(err).__name__.lower()
        or "resourceexhausted" in type(err).__name__.lower()
        for err in _iter_error_chain(exc)
    )


def _is_tool_use_failed(exc: BaseException) -> bool:
    return _extract_status_code(exc) == 400 and any(
        "tool_use_failed" in str(err) for err in _iter_error_chain(exc)
    )


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry transient 429, 5xx, timeout/connection, and Groq tool_use_failed errors."""
    if _is_rate_limit_error(exc) or _is_tool_use_failed(exc):
        return True
    status = _extract_status_code(exc)
    if status is not None and 500 <= status < 600:
        return True
    for err in _iter_error_chain(exc):
        if isinstance(err, (TimeoutError, httpx.TimeoutException, httpx.ConnectError)):
            return True
        name = type(err).__name__.lower()
        if any(
            tok in name
            for tok in ("timeout", "connectionerror", "internalserver", "serviceunavailable")
        ):
            return True
    return False


def _estimate_retry_after(providers: Sequence[str], exc: BaseException | None = None) -> int:
    if exc is not None:
        for err in _iter_error_chain(exc):
            response = getattr(err, "response", None)
            headers = getattr(response, "headers", None)
            if headers and hasattr(headers, "items"):
                for key, value in headers.items():
                    if str(key).lower() == "retry-after":
                        try:
                            return max(1, math.ceil(float(value)))
                        except ValueError:
                            pass

    waits = [
        _provider_limiters[p].retry_after_s()
        for p in providers
        if p in _provider_limiters
    ]
    return min(waits) if waits else max(1, math.ceil(_WINDOW_SECONDS / max(1, settings.rpm_limit)))


def _raise_model_busy(providers: Sequence[str], exc: BaseException | None = None) -> None:
    retry_after = _estimate_retry_after(providers, exc)
    raise ModelBusy(
        f"Model usage is high right now. Please try again in about {retry_after} seconds.",
        retry_after_s=retry_after,
    )


def _remaining_deadline_s(deadline: float | None) -> float | None:
    if deadline is None or deadline <= 0.0:
        return None
    return max(0.0, deadline - time.time())


async def _acquire_for_provider(
    provider: str,
    used_server_key: bool,
    wait_budget_s: float,
) -> bool:
    """Wait up to wait_budget_s for a single provider's sliding-window slot; fails fast if unreachable."""
    if not used_server_key:
        return True

    limiter = _provider_limiters[provider]
    if limiter.acquire(blocking=False):
        return True

    # Skips waiting when the oldest call will not expire before wait_budget_s elapses
    if wait_budget_s <= 0.0 or limiter.wait_seconds() > wait_budget_s:
        return False

    wait_deadline = time.monotonic() + wait_budget_s
    while True:
        remaining = wait_deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        wait_s = limiter.wait_seconds()
        if wait_s > remaining:
            return False
        # Sleeps until the next slot expires instead of fixed-interval polling
        await asyncio.sleep(min(wait_s + 0.05, remaining))
        if limiter.acquire(blocking=False):
            return True


def _chunk_text(message: BaseMessage) -> str:
    """Extract user-facing text from a streamed message chunk, skipping non-text blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif (
                isinstance(item, dict)
                and item.get("type") in (None, "text")
                and isinstance(item.get("text"), str)
            ):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _chunk_to_ai_message(acc: AIMessageChunk) -> AIMessage:
    """Convert an accumulated AIMessageChunk to an AIMessage with strict tool JSON validation."""
    tool_calls: list[dict[str, Any]] = []
    invalid_tool_calls: list[dict[str, Any]] = []

    if acc.tool_call_chunks:
        for tc_chunk in acc.tool_call_chunks:
            raw_args = tc_chunk.get("args")
            tc_name = tc_chunk.get("name") or ""
            tc_id = tc_chunk.get("id")
            try:
                parsed = json.loads(raw_args) if raw_args else {}
                if isinstance(parsed, dict):
                    tool_calls.append(
                        {
                            "name": tc_name,
                            "args": parsed,
                            "id": tc_id,
                            "type": "tool_call",
                        }
                    )
                else:
                    invalid_tool_calls.append(
                        {
                            "name": tc_name,
                            "args": raw_args,
                            "id": tc_id,
                            "error": "Tool arguments must be a JSON object",
                            "type": "invalid_tool_call",
                        }
                    )
            except Exception as exc:
                invalid_tool_calls.append(
                    {
                        "name": tc_name,
                        "args": raw_args,
                        "id": tc_id,
                        "error": str(exc),
                        "type": "invalid_tool_call",
                    }
                )
    else:
        tool_calls = [dict(tc) for tc in (acc.tool_calls or [])]
        invalid_tool_calls = [dict(tc) for tc in (acc.invalid_tool_calls or [])]

    return AIMessage(
        content=acc.content,
        additional_kwargs=dict(acc.additional_kwargs or {}),
        response_metadata=dict(acc.response_metadata or {}),
        usage_metadata=acc.usage_metadata,
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_tool_calls,
        id=acc.id,
    )


async def _invoke_with_retry(
    provider: str,
    api_key: str,
    used_server_key: bool,
    messages: Sequence[BaseMessage],
    tools: Sequence[Any] | None,
    *,
    has_failover: bool,
    deadline: float | None,
    on_text_delta: Callable[[str], None] | None = None,
    emitted_text: list[bool] | None = None,
) -> AIMessage:
    """Invoke a chat model with rate-limited retries and run-deadline enforcement."""
    model = _build_chat_model(
        provider,
        _chat_model_name(provider),
        api_key,
        used_server_key=used_server_key,
        use_sdk_retries=False,
    )
    runnable: Any = model.bind_tools(list(tools)) if tools else model
    msg_list = list(messages)

    # Retries transient failures up to LLM_RETRIES times while consuming a limiter slot per attempt
    for attempt in range(settings.llm_retries + 1):
        rem_run = _remaining_deadline_s(deadline)
        if rem_run is not None and rem_run <= 0.0:
            raise TimeoutError("Run deadline exceeded before model call")

        if attempt > 0:
            backoff = min(_MAX_RETRY_BACKOFF_S, 0.5 * (2 ** (attempt - 1))) + random.uniform(
                0.0, 0.25
            )
            if rem_run is not None and backoff >= rem_run:
                raise TimeoutError("Run deadline exceeded during retry backoff")
            await asyncio.sleep(backoff)

            rem_after_sleep = _remaining_deadline_s(deadline)
            wait_budget = settings.rate_wait_max_s
            if rem_after_sleep is not None:
                wait_budget = min(wait_budget, rem_after_sleep)
            if not await _acquire_for_provider(provider, used_server_key, wait_budget):
                _raise_model_busy([provider])

        rem_call = _remaining_deadline_s(deadline)
        call_timeout = (
            min(settings.llm_timeout_s, rem_call)
            if rem_call is not None
            else settings.llm_timeout_s
        )
        if call_timeout <= 0.0:
            raise TimeoutError("Run deadline exceeded before model call")

        try:
            if on_text_delta is None:
                # Clips upstream wait to both LLM_TIMEOUT_S and any remaining RUN_TIMEOUT_S budget
                result = await asyncio.wait_for(runnable.ainvoke(msg_list), timeout=call_timeout)
                if not isinstance(result, AIMessage):
                    raise LLMError(
                        f"Expected AIMessage from {provider}, got {type(result).__name__}"
                    )
                return result

            acc: AIMessageChunk | None = None
            fallback_msg: AIMessage | None = None
            streamed_non_ws = False
            leading_ws = ""
            async with asyncio.timeout(call_timeout):
                async for chunk in runnable.astream(msg_list):
                    if isinstance(chunk, AIMessageChunk):
                        acc = chunk if acc is None else acc + chunk
                    elif isinstance(chunk, AIMessage):
                        fallback_msg = chunk
                    else:
                        continue

                    delta = _chunk_text(chunk)
                    if delta:
                        if not streamed_non_ws:
                            if not delta.strip():
                                leading_ws += delta
                            else:
                                streamed_non_ws = True
                                if emitted_text is not None:
                                    emitted_text[0] = True
                                on_text_delta((leading_ws + delta).lstrip())
                                leading_ws = ""
                        else:
                            on_text_delta(delta)

            if acc is not None:
                return _chunk_to_ai_message(acc)
            if fallback_msg is not None:
                return fallback_msg
            raise LLMError(f"Empty response stream from {provider}")
        except Exception as exc:
            # Never retry after partial text has already been streamed to the client
            if emitted_text and emitted_text[0]:
                raise
            # Fails over immediately on 429 when a backup provider exists instead of hammering primary
            if _is_rate_limit_error(exc) and has_failover:
                raise
            if not _is_retryable_error(exc) or attempt >= settings.llm_retries:
                raise
            logger.warning(
                "Retrying %s after %s (attempt %d/%d)",
                provider,
                type(exc).__name__,
                attempt + 1,
                settings.llm_retries + 1,
            )

    raise LLMError(f"Exhausted retries for {provider}")


async def call_model(
    provider: str,
    messages: Sequence[BaseMessage],
    tools: Sequence[Any] | None = None,
    *,
    allow_failover: bool = True,
    deadline: float | None = None,
    on_text_delta: Callable[[str], None] | None = None,
) -> tuple[AIMessage, str, bool, bool]:
    """Call the preferred provider with sliding-window rate limiting, retries, and single failover.

    Returns (ai_message, provider_used, failover_used, used_server_key).
    """
    if provider not in _PROVIDERS:
        raise LLMError(f"Unsupported provider: {provider!r}")

    primary_key, primary_server = _resolve_api_key(provider)
    primary = (provider, primary_key, primary_server) if primary_key else None

    fallback = _other_provider(provider)
    secondary: tuple[str, str, bool] | None = None
    if allow_failover:
        fb_key, fb_server = _resolve_api_key(fallback)
        if fb_key:
            secondary = (fallback, fb_key, fb_server)

    if primary is None and secondary is None:
        raise LLMError("No API key configured for groq or gemini.")

    rem_run = _remaining_deadline_s(deadline)
    wait_budget = (
        min(settings.rate_wait_max_s, rem_run)
        if rem_run is not None
        else settings.rate_wait_max_s
    )

    chosen: tuple[str, str, bool] | None = None
    failover_used = False

    # Prefers the primary provider first; only falls back if primary cannot clear within wait_budget
    if primary is not None and await _acquire_for_provider(primary[0], primary[2], wait_budget):
        chosen = primary
    elif secondary is not None:
        rem_fb = _remaining_deadline_s(deadline)
        fb_budget = (
            min(settings.rate_wait_max_s, rem_fb)
            if rem_fb is not None
            else settings.rate_wait_max_s
        )
        if await _acquire_for_provider(secondary[0], secondary[2], fb_budget):
            chosen = secondary
            failover_used = True
            logger.info("Primary %s busy locally; failing over to %s", provider, secondary[0])

    if chosen is None:
        checked = [c[0] for c in (primary, secondary) if c is not None]
        _raise_model_busy(checked)

    chosen_provider, chosen_key, chosen_server = chosen
    can_failover_after_error = not failover_used and secondary is not None
    emitted_text = [False]

    try:
        response = await _invoke_with_retry(
            chosen_provider,
            chosen_key,
            chosen_server,
            messages,
            tools,
            has_failover=can_failover_after_error,
            deadline=deadline,
            on_text_delta=on_text_delta,
            emitted_text=emitted_text,
        )
        return response, chosen_provider, failover_used, chosen_server
    except ModelBusy:
        if not can_failover_after_error:
            raise
        first_exc: Exception = ModelBusy("Primary provider busy", retry_after_s=1)
    except Exception as exc:
        first_exc = exc

    logger.warning("Provider %s failed (%s)", chosen_provider, type(first_exc).__name__)
    if emitted_text[0] or not can_failover_after_error or secondary is None:
        if _is_rate_limit_error(first_exc):
            _raise_model_busy([chosen_provider], first_exc)
        raise LLMError(f"Model call failed on {chosen_provider}: {first_exc}") from first_exc

    fb_provider, fb_key, fb_server = secondary
    rem_fb = _remaining_deadline_s(deadline)
    fb_budget = (
        min(settings.rate_wait_max_s, rem_fb)
        if rem_fb is not None
        else settings.rate_wait_max_s
    )
    if not await _acquire_for_provider(fb_provider, fb_server, fb_budget):
        _raise_model_busy([chosen_provider, fb_provider], first_exc)

    logger.info("Failing over from %s to %s", chosen_provider, fb_provider)
    try:
        response = await _invoke_with_retry(
            fb_provider,
            fb_key,
            fb_server,
            messages,
            tools,
            has_failover=False,
            deadline=deadline,
            on_text_delta=on_text_delta,
            emitted_text=emitted_text,
        )
        return response, fb_provider, True, fb_server
    except ModelBusy:
        raise
    except Exception as second_exc:
        logger.warning(
            "Failover provider %s failed (%s)", fb_provider, type(second_exc).__name__
        )
        if _is_rate_limit_error(second_exc):
            _raise_model_busy([fb_provider], second_exc)
        raise LLMError(
            f"Model call failed on {chosen_provider} and failover {fb_provider}: {second_exc}"
        ) from second_exc