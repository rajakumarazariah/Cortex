# app/router.py
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import logging

from google import genai
from google.genai import types

from app.agent.models import router_limiter
from app.config import settings

logger = logging.getLogger(__name__)

__all__ = ["RouteDecision", "close_router_client", "route"]

# Caps cached routing verdicts in memory to avoid repeat Decisions API calls on identical prompts
_CACHE_MAX_SIZE = 128

_ROUTE_QUESTIONS: dict[str, dict[str, object]] = {
    "route": {
        "type": "choice",
        "instructions": "Which handling tier best fits this user message?",
        "criteria": {
            "simple": "Casual chat or simple factual Q&A that needs no code execution or files.",
            "tools": "Single-step calculation or running one short script with no multi-step file workflow.",
            "hard": "Multi-step coding or file workflows (e.g. write then read/process in steps), complex reasoning, or long analysis.",
        },
    },
}

_ROUTE_TO_PROVIDER: dict[str, str] = {
    "simple": settings.route_simple,
    "tools": settings.route_tools,
    "hard": settings.route_hard,
}


@dataclass(frozen=True, slots=True)
class RouteDecision:
    provider: str
    route: str
    confidence: float
    fallback_used: bool


# In-memory LRU cache keyed on normalized message text; safe under a single uvicorn worker
_route_cache: OrderedDict[str, RouteDecision] = OrderedDict()
# Reused server-key genai.Client to avoid per-request TLS handshakes and client leaks
_server_client: genai.Client | None = None


def _router_http_options() -> types.HttpOptions:
    # Aligns SDK HTTP timeout (ms) with ROUTER_TIMEOUT_S and disables hidden SDK retries
    return types.HttpOptions(
        api_version="v1beta",
        timeout=max(1000, int(settings.router_timeout_s * 1000)),
        retry_options=types.HttpRetryOptions(attempts=1),
    )


def _get_server_client(api_key: str) -> genai.Client:
    global _server_client
    if _server_client is None:
        _server_client = genai.Client(
            api_key=api_key,
            http_options=_router_http_options(),
        )
    return _server_client


async def close_router_client() -> None:
    """Close the cached server-key genai.Client cleanly during FastAPI shutdown."""
    global _server_client
    client = _server_client
    _server_client = None
    if client is None:
        return
    try:
        await client.aio.aclose()
    finally:
        client.close()


def _normalize(message: str) -> str:
    return " ".join(message.strip().lower().split())


def _cache_get(key: str) -> RouteDecision | None:
    decision = _route_cache.get(key)
    if decision is not None:
        _route_cache.move_to_end(key)
    return decision


def _cache_put(key: str, decision: RouteDecision) -> None:
    _route_cache[key] = decision
    _route_cache.move_to_end(key)
    # Evicts the oldest entry once the cache exceeds _CACHE_MAX_SIZE to bound memory
    if len(_route_cache) > _CACHE_MAX_SIZE:
        _route_cache.popitem(last=False)


def _fallback(route_label: str = "fallback", confidence: float = 0.0) -> RouteDecision:
    return RouteDecision(
        provider=settings.default_provider,
        route=route_label,
        confidence=confidence,
        fallback_used=True,
    )


async def route(
    message: str,
    byo_gemini_key: str | None = None,
) -> RouteDecision:
    """Classify a user message with Gemini Decisions API and map it to a provider."""
    normalized = _normalize(message)
    if not normalized:
        return _fallback()

    cached = _cache_get(normalized)
    if cached is not None:
        logger.debug("Router cache hit: route=%s provider=%s", cached.route, cached.provider)
        return cached

    byo_key = (byo_gemini_key or "").strip()
    using_byo = bool(byo_key)
    api_key = byo_key if using_byo else settings.gemini_api_key
    if not api_key:
        logger.debug("No Gemini API key available for router; falling back to default provider")
        return _fallback()

    # Fails open to default_provider instead of waiting when router RPM quota is exhausted
    if not using_byo and not router_limiter.acquire(blocking=False):
        logger.warning("Router rate limit reached; falling back to %s", settings.default_provider)
        return _fallback()

    ephemeral_client: genai.Client | None = None
    try:
        if using_byo:
            ephemeral_client = genai.Client(
                api_key=api_key,
                http_options=_router_http_options(),
            )
            client = ephemeral_client
        else:
            client = _get_server_client(api_key)

        # Bounds router wait time to ROUTER_TIMEOUT_S so routing never stalls a chat turn
        result = await asyncio.wait_for(
            client.aio.decisions.create(
                model=settings.router_model,
                input=message,
                questions=_ROUTE_QUESTIONS,
            ),
            timeout=settings.router_timeout_s,
        )
    except TimeoutError:
        logger.warning(
            "Router timed out after %ss; falling back to %s",
            settings.router_timeout_s,
            settings.default_provider,
        )
        return _fallback()
    except Exception as exc:
        logger.warning(
            "Router call failed (%s); falling back to %s",
            type(exc).__name__,
            settings.default_provider,
        )
        return _fallback()
    finally:
        # Closes both async and sync sessions on ephemeral BYO clients to prevent socket leaks
        if ephemeral_client is not None:
            try:
                await ephemeral_client.aio.aclose()
            finally:
                ephemeral_client.close()

    answers = getattr(result, "answers", None) or {}
    answer = answers.get("route")
    choice = getattr(answer, "choice", None)
    raw_confidence = getattr(answer, "confidence", None)

    if (
        not isinstance(choice, str)
        or choice not in _ROUTE_TO_PROVIDER
        or raw_confidence is None
    ):
        logger.warning(
            "Router returned unexpected payload; falling back to %s",
            settings.default_provider,
        )
        return _fallback()

    confidence = float(raw_confidence)

    # Falls back to default_provider when classifier confidence is below ROUTER_MIN_CONFIDENCE
    if confidence < settings.router_min_confidence:
        decision = _fallback(route_label=choice, confidence=confidence)
    else:
        decision = RouteDecision(
            provider=_ROUTE_TO_PROVIDER[choice],
            route=choice,
            confidence=confidence,
            fallback_used=False,
        )

    _cache_put(normalized, decision)
    logger.debug(
        "Routed message: route=%s confidence=%.2f provider=%s fallback=%s",
        decision.route,
        decision.confidence,
        decision.provider,
        decision.fallback_used,
    )
    return decision