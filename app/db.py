# app/db.py
from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from app.config import settings

logger = logging.getLogger(__name__)

# Keeps one idle connection warm while capping peak connections for Neon free tier and a single worker
_POOL_MIN_SIZE = 1
_POOL_MAX_SIZE = 10
# Closes idle connections after 5 minutes so Neon can scale to zero cleanly
_POOL_MAX_IDLE_S = 300.0
# Bounds startup wait so a bad DATABASE_URL fails fast instead of hanging lifespan
_POOL_OPEN_TIMEOUT_S = 15.0

_pool: AsyncConnectionPool[Any] | None = None

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS users (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS conversations (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        title TEXT NOT NULL DEFAULT 'New chat',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
        ON conversations (user_id, updated_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS usage_daily (
        user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        day DATE NOT NULL DEFAULT (now() AT TIME ZONE 'utc')::date,
        llm_calls INT NOT NULL DEFAULT 0,
        tokens INT NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, day)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
        provider TEXT NOT NULL,
        route TEXT,
        route_confidence DOUBLE PRECISION,
        steps INT NOT NULL DEFAULT 0,
        stop_reason TEXT,
        failover BOOLEAN NOT NULL DEFAULT FALSE,
        latency_ms INT NOT NULL DEFAULT 0,
        tokens INT NOT NULL DEFAULT 0,
        trace JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_runs_user_created
        ON runs (user_id, created_at DESC)
    """,
)


async def open_db() -> None:
    """Open the shared AsyncConnectionPool and ensure app tables exist."""
    global _pool
    if _pool is not None:
        return

    _pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=_POOL_MIN_SIZE,
        max_size=_POOL_MAX_SIZE,
        max_idle=_POOL_MAX_IDLE_S,
        # Defers opening connections until await open() inside FastAPI lifespan
        open=False,
        # Pings borrowed connections so stale Neon connections are replaced automatically
        check=AsyncConnectionPool.check_connection,
        kwargs={
            # Required by LangGraph's AsyncPostgresSaver and AsyncPostgresStore
            "autocommit": True,
            # Returns rows as dicts, required by LangGraph's Postgres checkpointer
            "row_factory": dict_row,
            # Disables server-side prepared statements to avoid errors behind Neon's PgBouncer pooler
            "prepare_threshold": None,
        },
    )
    await _pool.open(wait=True, timeout=_POOL_OPEN_TIMEOUT_S)

    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            for statement in _SCHEMA_STATEMENTS:
                await cur.execute(statement)

    logger.info("Database pool opened and application schema verified")


async def close_db() -> None:
    """Close the shared AsyncConnectionPool cleanly on shutdown."""
    global _pool
    if _pool is None:
        return
    await _pool.close()
    _pool = None
    logger.info("Database pool closed")


def get_pool() -> AsyncConnectionPool[Any]:
    """Return the active AsyncConnectionPool for app queries, checkpointer, and store."""
    if _pool is None:
        raise RuntimeError("Database pool is not open. Call open_db() first.")
    return _pool


# --- Users ---


async def create_user(email: str, password_hash: str) -> dict[str, Any]:
    normalized = email.strip().lower()
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO users (email, password_hash)
                VALUES (%s, %s)
                RETURNING id, email, created_at
                """,
                (normalized, password_hash),
            )
            row = await cur.fetchone()
    if row is None:
        raise RuntimeError("Failed to insert user")
    return row


async def get_user_by_email(email: str) -> dict[str, Any] | None:
    normalized = email.strip().lower()
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, email, password_hash, created_at
                FROM users
                WHERE email = %s
                """,
                (normalized,),
            )
            return await cur.fetchone()


async def get_user(user_id: UUID | str) -> dict[str, Any] | None:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, email, created_at
                FROM users
                WHERE id = %s
                """,
                (user_id,),
            )
            return await cur.fetchone()


# --- Conversations ---


async def create_conversation(
    user_id: UUID | str,
    title: str = "New chat",
) -> dict[str, Any]:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO conversations (user_id, title)
                VALUES (%s, %s)
                RETURNING id, user_id, title, created_at, updated_at
                """,
                (user_id, title),
            )
            row = await cur.fetchone()
    if row is None:
        raise RuntimeError("Failed to create conversation")
    return row


async def list_conversations(user_id: UUID | str) -> list[dict[str, Any]]:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, user_id, title, created_at, updated_at
                FROM conversations
                WHERE user_id = %s
                ORDER BY updated_at DESC
                """,
                (user_id,),
            )
            return await cur.fetchall()


async def get_conversation(
    conversation_id: UUID | str,
    user_id: UUID | str,
) -> dict[str, Any] | None:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, user_id, title, created_at, updated_at
                FROM conversations
                WHERE id = %s AND user_id = %s
                """,
                (conversation_id, user_id),
            )
            return await cur.fetchone()


async def touch_conversation(
    conversation_id: UUID | str,
    title: str | None = None,
) -> None:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            if title is not None:
                await cur.execute(
                    """
                    UPDATE conversations
                    SET title = %s, updated_at = now()
                    WHERE id = %s
                    """,
                    (title, conversation_id),
                )
            else:
                await cur.execute(
                    """
                    UPDATE conversations
                    SET updated_at = now()
                    WHERE id = %s
                    """,
                    (conversation_id,),
                )


# --- Daily Usage ---


async def get_usage_today(user_id: UUID | str) -> dict[str, int]:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT llm_calls, tokens
                FROM usage_daily
                WHERE user_id = %s
                  AND day = (now() AT TIME ZONE 'utc')::date
                """,
                (user_id,),
            )
            row = await cur.fetchone()
    if row is None:
        return {"llm_calls": 0, "tokens": 0}
    return {"llm_calls": int(row["llm_calls"]), "tokens": int(row["tokens"])}


async def add_usage(
    user_id: UUID | str,
    calls: int,
    tokens: int,
) -> dict[str, Any]:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO usage_daily (user_id, day, llm_calls, tokens)
                VALUES (%s, (now() AT TIME ZONE 'utc')::date, %s, %s)
                ON CONFLICT (user_id, day) DO UPDATE
                SET llm_calls = usage_daily.llm_calls + EXCLUDED.llm_calls,
                    tokens = usage_daily.tokens + EXCLUDED.tokens
                RETURNING user_id, day, llm_calls, tokens
                """,
                (user_id, calls, tokens),
            )
            row = await cur.fetchone()
    if row is None:
        raise RuntimeError("Failed to upsert daily usage")
    return row


# --- Runs ---


async def save_run(
    *,
    user_id: UUID | str,
    conversation_id: UUID | str | None,
    provider: str,
    route: str | None,
    route_confidence: float | None,
    steps: int,
    stop_reason: str | None,
    failover: bool,
    latency_ms: int,
    tokens: int,
    trace: dict[str, Any] | list[Any] | None = None,
) -> dict[str, Any]:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO runs (
                    user_id,
                    conversation_id,
                    provider,
                    route,
                    route_confidence,
                    steps,
                    stop_reason,
                    failover,
                    latency_ms,
                    tokens,
                    trace
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING
                    id,
                    user_id,
                    conversation_id,
                    provider,
                    route,
                    route_confidence,
                    steps,
                    stop_reason,
                    failover,
                    latency_ms,
                    tokens,
                    trace,
                    created_at
                """,
                (
                    user_id,
                    conversation_id,
                    provider,
                    route,
                    route_confidence,
                    steps,
                    stop_reason,
                    failover,
                    latency_ms,
                    tokens,
                    Jsonb(trace if trace is not None else {}),
                ),
            )
            row = await cur.fetchone()
    if row is None:
        raise RuntimeError("Failed to save run")
    return row


# Caps default query size so run history stays fast and bounded
async def recent_runs(
    user_id: UUID | str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    id,
                    user_id,
                    conversation_id,
                    provider,
                    route,
                    route_confidence,
                    steps,
                    stop_reason,
                    failover,
                    latency_ms,
                    tokens,
                    trace,
                    created_at
                FROM runs
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (user_id, limit),
            )
            return await cur.fetchall()