
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.postgres.aio import AsyncPostgresStore
from pydantic import BaseModel, field_validator

from app import auth, db, router, usage
from app.agent import models
from app.agent.graph import build_graph
from app.agent.state import ModelChoice
from app.config import settings
from app.sandbox import docker_sandbox as sandbox


def selector_loop_setup(use_subprocess: bool = False) -> None:
    """Force SelectorEventLoop on Windows before uvicorn creates the event loop."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(
            asyncio.WindowsSelectorEventLoopPolicy()
        )


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"

# Runs idle sandbox container cleanup every 5 minutes to reclaim host memory
_SANDBOX_CLEANUP_INTERVAL_S = 300.0
# Caps auto-generated conversation titles to 40 chars without spending an LLM call
_TITLE_MAX_CHARS = 40
# Caps /traces query size so run-history responses stay fast and bounded
_TRACES_MAX_LIMIT = 50
# Hard LangGraph transition backstop above MAX_STEPS to prevent runaway cycles
_GRAPH_RECURSION_LIMIT = settings.max_steps * 4 + 5
# Extracts retry-after seconds from ModelBusy messages returned by agent_node
_RETRY_AFTER_RE = re.compile(r"(\d+)\s+second")


# --- Schemas ---


class CreateConversationRequest(BaseModel):
    message: str | None = None
    title: str | None = None


class ChatRequest(BaseModel):
    message: str
    model: ModelChoice = "auto"

    @field_validator("message")
    @classmethod
    def require_non_empty_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty")
        return cleaned


# --- Helpers ---


def _make_title(text: str | None) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned[:_TITLE_MAX_CHARS] if cleaned else "New chat"


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def _serialize_message(message: BaseMessage) -> dict[str, Any] | None:
    if isinstance(message, HumanMessage):
        return {
            "id": message.id,
            "role": "user",
            "content": _message_text(message),
        }
    if isinstance(message, AIMessage):
        payload: dict[str, Any] = {
            "id": message.id,
            "role": "assistant",
            "content": _message_text(message),
        }
        if message.tool_calls:
            payload["tool_calls"] = message.tool_calls
        return payload
    if isinstance(message, ToolMessage):
        return {
            "id": message.id,
            "role": "tool",
            "name": message.name,
            "tool_call_id": message.tool_call_id,
            "content": _message_text(message),
        }
    return None


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _has_byo_for_choice(model_choice: ModelChoice, byo_keys: dict[str, str]) -> bool:
    # Auto routing can invoke either provider, so both BYO keys are required to bypass server quotas
    if model_choice == "auto":
        return "groq" in byo_keys and "gemini" in byo_keys
    return model_choice in byo_keys


def _parse_busy_retry_after(message: str) -> int:
    match = _RETRY_AFTER_RE.search(message)
    if match:
        return max(1, int(match.group(1)))
    return max(1, math.ceil(60.0 / max(1, settings.rpm_limit)))


def _quota_response(exc: usage.QuotaExceeded) -> JSONResponse:
    headers = (
        {"Retry-After": str(exc.retry_after_s)}
        if exc.retry_after_s is not None
        else None
    )
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "type": "quota",
            "message": exc.message,
            "retry_after_s": exc.retry_after_s,
        },
        headers=headers,
    )


def _get_graph() -> CompiledStateGraph:
    graph = getattr(app.state, "graph", None)
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent graph is not initialized",
        )
    return graph


async def _sandbox_cleanup_loop() -> None:
    while True:
        await asyncio.sleep(_SANDBOX_CLEANUP_INTERVAL_S)
        try:
            removed = await sandbox.cleanup_idle()
            if removed:
                logger.info("Cleaned up %d idle sandbox container(s)", removed)
        except Exception:
            logger.exception("Idle sandbox cleanup failed")


# --- Lifespan ---


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    await db.open_db()
    cleanup_task: asyncio.Task[None] | None = None
    try:
        pool = db.get_pool()
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        store = AsyncPostgresStore(pool)
        await store.setup()

        application.state.checkpointer = checkpointer
        application.state.store = store
        application.state.graph = build_graph(checkpointer=checkpointer, store=store)

        cleanup_task = asyncio.create_task(_sandbox_cleanup_loop())
        logger.info("harness-chat startup complete")
        yield
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()
            try:
                await cleanup_task
            except asyncio.CancelledError:
                pass
        await db.close_db()
        logger.info("harness-chat shutdown complete")
        await router.close_router_client()



app = FastAPI(title="harness-chat", lifespan=lifespan)
app.include_router(auth.router)


# --- Conversations ---


@app.get("/conversations")
async def list_conversations(
    user: dict[str, Any] = Depends(auth.current_user),
) -> list[dict[str, Any]]:
    return await db.list_conversations(user["id"])


@app.post("/conversations", status_code=status.HTTP_201_CREATED)
async def create_conversation(
    body: CreateConversationRequest | None = None,
    user: dict[str, Any] = Depends(auth.current_user),
) -> dict[str, Any]:
    raw_title = (body.title or body.message) if body is not None else None
    return await db.create_conversation(user["id"], title=_make_title(raw_title))


@app.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: UUID,
    user: dict[str, Any] = Depends(auth.current_user),
) -> dict[str, Any]:
    conv = await db.get_conversation(conversation_id, user["id"])
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )

    graph = _get_graph()
    snapshot = await graph.aget_state(
        {"configurable": {"thread_id": str(conversation_id)}}
    )
    values = snapshot.values if snapshot and snapshot.values else {}
    raw_messages = values.get("messages", [])

    messages = [
        item
        for msg in raw_messages
        if isinstance(msg, BaseMessage)
        if (item := _serialize_message(msg)) is not None
    ]
    return {
        "conversation_id": str(conversation_id),
        "title": conv["title"],
        "summary": values.get("summary", ""),
        "messages": messages,
    }


# --- Chat (SSE) ---


@app.post("/chat/{conversation_id}", response_model=None)
async def chat(
    conversation_id: UUID,
    body: ChatRequest,
    user: dict[str, Any] = Depends(auth.current_user),
    x_groq_key: str | None = Header(default=None, alias="X-Groq-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-Key"),
) -> StreamingResponse | JSONResponse:
    conv = await db.get_conversation(conversation_id, user["id"])
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )

    # Collects BYO keys for per-request ContextVar injection; never logged or persisted
    byo_keys: dict[str, str] = {}
    if x_groq_key and x_groq_key.strip():
        byo_keys["groq"] = x_groq_key.strip()
    if x_gemini_key and x_gemini_key.strip():
        byo_keys["gemini"] = x_gemini_key.strip()

    # Checks per-minute and daily quotas before streaming unless BYO keys cover the chosen provider
    if not _has_byo_for_choice(body.model, byo_keys):
        try:
            await usage.check_user_allowed(user["id"])
        except usage.QuotaExceeded as exc:
            return _quota_response(exc)

    # Acquires the per-user concurrent run slot before HTTP 200 SSE headers are sent
    slot_cm = usage.run_slot(user["id"])
    try:
        await slot_cm.__aenter__()
    except usage.QuotaExceeded as exc:
        return _quota_response(exc)

    try:
        new_title = _make_title(body.message) if conv["title"] == "New chat" else None
        await db.touch_conversation(conversation_id, title=new_title)
        graph = _get_graph()
    except BaseException:
        await slot_cm.__aexit__(None, None, None)
        raise

    run_config: RunnableConfig = {
        "configurable": {
            "thread_id": str(conversation_id),
            "user_id": str(user["id"]),
        },
        "recursion_limit": _GRAPH_RECURSION_LIMIT,
    }
    graph_input: dict[str, Any] = {
        "messages": [HumanMessage(content=body.message)],
        "model_choice": body.model,
        "provider": "",
        "route": {},
        "steps": 0,
        # Hard wall-clock deadline checked after each agent step
        "deadline": time.time() + settings.run_timeout_s,
        "stop_reason": None,
        "failover_used": False,
        "tokens": 0,
    }

    async def event_stream() -> AsyncIterator[str]:
        start_mono = time.monotonic()
        default_provider = (
            body.model if body.model != "auto" else settings.default_provider
        )
        provider = default_provider
        route_label: str | None = None
        route_confidence: float | None = None
        steps = 0
        tokens = 0
        failover_used = False
        stop_reason: str | None = None
        trace_events: list[dict[str, Any]] = []
        error_detail: str | None = None
        done_sent = False

        # Scopes BYO API keys strictly to this streaming task via ContextVar
        keys_token = models.request_keys.set(byo_keys)
        streamed_text_in_step = False
        try:
            async for mode, chunk in graph.astream(
                graph_input,
                config=run_config,
                stream_mode=["updates", "custom"],
            ):
                if mode == "custom":
                    if (
                        isinstance(chunk, dict)
                        and chunk.get("type") == "text"
                        and isinstance(chunk.get("content"), str)
                        and chunk["content"]
                    ):
                        streamed_text_in_step = True
                        yield _sse({"type": "text", "content": chunk["content"]})
                    continue

                if mode != "updates" or not isinstance(chunk, dict):
                    continue

                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue

                    if node_name == "router":
                        provider = str(update.get("provider") or provider)
                        route_info = update.get("route") or {}
                        route_label = route_info.get("route")
                        raw_conf = route_info.get("confidence")
                        route_confidence = (
                            float(raw_conf) if raw_conf is not None else None
                        )
                        event = {
                            "type": "route",
                            "provider": provider,
                            "route": route_label,
                            "confidence": route_confidence,
                            "fallback_used": bool(
                                route_info.get("fallback_used", False)
                            ),
                        }
                        trace_events.append(event)
                        yield _sse(event)

                    elif node_name == "agent":
                        if update.get("provider"):
                            provider = str(update["provider"])
                        if "steps" in update:
                            steps = int(update["steps"])
                        if "tokens" in update:
                            tokens = int(update["tokens"])
                        if "failover_used" in update:
                            failover_used = bool(update["failover_used"])

                        msgs = update.get("messages") or []
                        last_ai = msgs[-1] if msgs and isinstance(msgs[-1], AIMessage) else None

                        if update.get("stop_reason") == "busy":
                            streamed_text_in_step = False
                            stop_reason = "busy"
                            busy_msg = (
                                _message_text(last_ai)
                                if last_ai is not None
                                else "Model usage is high right now. Please try again shortly."
                            )
                            busy_event = {
                                "type": "busy",
                                "message": busy_msg,
                                "retry_after_s": _parse_busy_retry_after(busy_msg),
                            }
                            trace_events.append(busy_event)
                            yield _sse(busy_event)
                            continue

                        if last_ai is not None:
                            text = _message_text(last_ai).strip()
                            if text:
                                if not streamed_text_in_step:
                                    yield _sse({"type": "text", "content": text})
                                trace_events.append({"type": "text", "chars": len(text)})

                            for call in last_ai.tool_calls or []:
                                tc_event = {
                                    "type": "tool_call",
                                    "id": call.get("id"),
                                    "name": call.get("name"),
                                    "args": call.get("args"),
                                }
                                trace_events.append(tc_event)
                                yield _sse(tc_event)

                        streamed_text_in_step = False

                    elif node_name in ("tools", "repair"):
                        for msg in update.get("messages") or []:
                            if not isinstance(msg, ToolMessage):
                                continue
                            content = _message_text(msg)
                            tr_event = {
                                "type": "tool_result",
                                "tool_call_id": msg.tool_call_id,
                                "name": msg.name,
                                "content": content,
                            }
                            trace_events.append(
                                {
                                    "type": "tool_result",
                                    "node": node_name,
                                    "name": msg.name,
                                    "chars": len(content),
                                }
                            )
                            yield _sse(tr_event)

                    elif node_name == "stop":
                        stop_reason = str(update.get("stop_reason") or "max_steps")
                        for msg in update.get("messages") or []:
                            if isinstance(msg, AIMessage):
                                text = _message_text(msg).strip()
                                if text:
                                    trace_events.append(
                                        {"type": "stop", "reason": stop_reason}
                                    )
                                    yield _sse({"type": "text", "content": text})

                    elif node_name == "summarize":
                        if "tokens" in update:
                            tokens = int(update["tokens"])
                        stop_reason = str(update.get("stop_reason") or "done")
                        if "summary" in update:
                            trace_events.append({"type": "summarize"})

            if stop_reason is None:
                stop_reason = "done"

        except models.ModelBusy as exc:
            stop_reason = "busy"
            busy_event = {
                "type": "busy",
                "message": exc.message,
                "retry_after_s": exc.retry_after_s,
            }
            trace_events.append(busy_event)
            yield _sse(busy_event)

        except asyncio.CancelledError:
            stop_reason = "cancelled"
            raise

        except Exception as exc:
            stop_reason = "error"
            error_detail = f"{type(exc).__name__}: {exc}"
            logger.exception("Chat run failed for conversation %s", conversation_id)
            err_msg = (
                str(exc)
                if isinstance(exc, models.LLMError)
                else "An unexpected error occurred while generating a response."
            )
            trace_events.append({"type": "error", "error": type(exc).__name__})
            yield _sse({"type": "error", "message": err_msg})

        else:
            latency_ms = int((time.monotonic() - start_mono) * 1000)
            done_sent = True
            yield _sse(
                {
                    "type": "done",
                    "stop_reason": stop_reason,
                    "steps": steps,
                    "latency_ms": latency_ms,
                    "provider": provider,
                    "failover_used": failover_used,
                    "tokens": tokens,
                }
            )

        finally:
            latency_ms = int((time.monotonic() - start_mono) * 1000)
            if not done_sent and stop_reason != "cancelled":
                yield _sse(
                    {
                        "type": "done",
                        "stop_reason": stop_reason or "error",
                        "steps": steps,
                        "latency_ms": latency_ms,
                        "provider": provider,
                        "failover_used": failover_used,
                        "tokens": tokens,
                    }
                )

            trace_payload: dict[str, Any] = {"events": trace_events}
            if error_detail is not None:
                trace_payload["error"] = error_detail

            try:
                # Shields run-trace persistence so disconnects still record the completed/cancelled run
                await asyncio.shield(
                    db.save_run(
                        user_id=user["id"],
                        conversation_id=conversation_id,
                        provider=provider,
                        route=route_label,
                        route_confidence=route_confidence,
                        steps=steps,
                        stop_reason=stop_reason,
                        failover=failover_used,
                        latency_ms=latency_ms,
                        tokens=tokens,
                        trace=trace_payload,
                    )
                )
            except BaseException:
                logger.exception(
                    "Failed to save run trace for conversation %s", conversation_id
                )
            finally:
                models.request_keys.reset(keys_token)
                await slot_cm.__aexit__(None, None, None)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Usage, Traces & Health ---


@app.get("/usage")
async def get_usage(
    user: dict[str, Any] = Depends(auth.current_user),
) -> dict[str, int]:
    return await usage.get_usage_summary(user["id"])


@app.get("/traces")
async def get_traces(
    limit: int = Query(default=10, ge=1, le=_TRACES_MAX_LIMIT),
    user: dict[str, Any] = Depends(auth.current_user),
) -> list[dict[str, Any]]:
    return await db.recent_runs(user["id"], limit=limit)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Unauthenticated liveness/DB probe for container healthchecks."""
    try:
        async with db.get_pool().connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1 AS ok")
                await cur.fetchone()
    except Exception as exc:
        logger.warning("Health check failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        ) from exc

    return {
        "status": "ok",
        "db": "ok",
        "sandbox_enabled": settings.enable_sandbox,
    }


# Mounted last so API routes always match before the static frontend fallback
app.mount(
    "/",
    StaticFiles(directory=_STATIC_DIR, html=True, check_dir=False),
    name="static",
)


# --- Application Entry Point ---

if __name__ == "__main__":
    import uvicorn

    config = uvicorn.Config(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        workers=1,
        loop="none",
    )
    server = uvicorn.Server(config)

    if sys.platform == "win32":
        asyncio.run(
            server.serve(),
            loop_factory=asyncio.SelectorEventLoop,
        )
    else:
        server.run()
