# app/usage.py
from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import logging
import math
import time
from typing import Any
from uuid import UUID

from app import db
from app.config import settings

logger = logging.getLogger(__name__)

# Defines the 60-second sliding window used to enforce USER_RUNS_PER_MIN
_WINDOW_SECONDS = 60.0

# In-memory per-user trackers; safe because uvicorn runs with a single worker
_run_timestamps: dict[str, deque[float]] = {}
_active_runs: dict[str, int] = {}


class QuotaExceeded(Exception):
    """Raised when a user hits a per-minute, daily, or concurrent run limit."""

    def __init__(
        self,
        kind: str,
        message: str,
        retry_after_s: int | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retry_after_s = retry_after_s


def _prune_window(user_key: str, now: float) -> deque[float]:
    timestamps = _run_timestamps.get(user_key)
    if timestamps is None:
        return deque()

    cutoff = now - _WINDOW_SECONDS
    while timestamps and timestamps[0] <= cutoff:
        timestamps.popleft()

    if not timestamps:
        _run_timestamps.pop(user_key, None)
        return deque()

    return timestamps


def _seconds_until_utc_midnight() -> int:
    now = datetime.now(timezone.utc)
    next_midnight = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return max(1, math.ceil((next_midnight - now).total_seconds()))


async def check_user_allowed(user_id: UUID | str) -> None:
    """Enforce per-minute and daily quotas; callers skip this for BYO-key requests."""
    user_key = str(user_id)
    now = time.monotonic()
    timestamps = _prune_window(user_key, now)

    # Caps burst runs per minute so one user cannot exhaust shared provider RPM
    if len(timestamps) >= settings.user_runs_per_min:
        retry_after = max(1, math.ceil(_WINDOW_SECONDS - (now - timestamps[0])))
        logger.warning("Per-minute quota exceeded for user %s", user_key)
        raise QuotaExceeded(
            kind="per_minute",
            message=(
                f"You're sending messages a bit too quickly (limit: {settings.user_runs_per_min} "
                f"runs per minute). Please try again in {retry_after} seconds."
            ),
            retry_after_s=retry_after,
        )

    usage = await db.get_usage_today(user_id)

    # Caps daily LLM calls per user to protect shared free-tier quotas
    if usage["llm_calls"] >= settings.user_daily_llm_calls:
        retry_after = _seconds_until_utc_midnight()
        logger.warning("Daily quota exceeded for user %s", user_key)
        raise QuotaExceeded(
            kind="daily",
            message=(
                f"You've reached today's limit of {settings.user_daily_llm_calls} model calls. "
                "It resets at 00:00 UTC."
            ),
            retry_after_s=retry_after,
        )


@asynccontextmanager
async def run_slot(user_id: UUID | str) -> AsyncIterator[None]:
    """Reserve a concurrent run slot and record the run start in the 60s window."""
    user_key = str(user_id)
    active = _active_runs.get(user_key, 0)

    # Caps active streams per user so parallel requests cannot starve other users
    if active >= settings.user_max_concurrent_runs:
        logger.warning("Concurrent run limit exceeded for user %s", user_key)
        if settings.user_max_concurrent_runs == 1:
            msg = (
                "You already have a response in progress. "
                "Please wait for it to finish before starting another."
            )
        else:
            msg = (
                f"You already have {settings.user_max_concurrent_runs} responses in progress. "
                "Please wait for one to finish before starting another."
            )
        raise QuotaExceeded(kind="concurrent", message=msg, retry_after_s=None)

    now = time.monotonic()
    timestamps = _prune_window(user_key, now)
    timestamps.append(now)
    _run_timestamps[user_key] = timestamps
    _active_runs[user_key] = active + 1

    try:
        yield
    finally:
        remaining = _active_runs.get(user_key, 1) - 1
        if remaining <= 0:
            _active_runs.pop(user_key, None)
        else:
            _active_runs[user_key] = remaining


async def record_usage(
    user_id: UUID | str,
    calls: int,
    tokens: int,
) -> dict[str, Any]:
    """Persist completed LLM call and token counts for today."""
    return await db.add_usage(user_id, calls, tokens)


async def get_usage_summary(user_id: UUID | str) -> dict[str, int]:
    """Return today's call count and configured per-user limits."""
    usage = await db.get_usage_today(user_id)
    return {
        "calls_today": usage["llm_calls"],
        "daily_limit": settings.user_daily_llm_calls,
        "runs_per_min_limit": settings.user_runs_per_min,
    }