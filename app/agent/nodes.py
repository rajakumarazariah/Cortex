# app/agent/nodes.py
from collections import Counter
from collections.abc import Callable
import json
import logging
import time
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.store.base import BaseStore

from app import router, skills, usage
from app.agent import models
from app.agent.state import AgentState
from app.agent.tools import get_tools
from app.config import settings

logger = logging.getLogger(__name__)

# Caps retrieved user memories so the system prompt stays compact across long-lived accounts
_MEMORY_FETCH_LIMIT = 10
# Trips the loop breaker if the model repeats the exact same (tool, args) call 3 times in one turn
_MAX_REPEATED_TOOL_CALLS = 3

_STOP_REASON_TEXT: dict[str, str] = {
    "max_steps": f"it reached the maximum of {settings.max_steps} agent steps",
    "timeout": f"it exceeded the {settings.run_timeout_s:g}s run time limit",
    "repeated_call": f"it repeated the same tool call {_MAX_REPEATED_TOOL_CALLS} times this turn",
}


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


def _extract_tokens(message: AIMessage) -> int:
    meta = message.usage_metadata or {}
    total = meta.get("total_tokens")
    if isinstance(total, int):
        return total
    return int(meta.get("input_tokens") or 0) + int(meta.get("output_tokens") or 0)


def _get_user_id(config: RunnableConfig) -> str | None:
    configurable = config.get("configurable") or {}
    raw = configurable.get("user_id")
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _get_stream_writer_safe() -> Callable[[Any], None] | None:
    try:
        writer = get_stream_writer()
        return writer if callable(writer) else None
    except Exception:
        return None


def _current_turn_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return messages[idx:]
    return messages


def _has_repeated_tool_call(messages: list[AnyMessage]) -> bool:
    counts: Counter[tuple[str, str]] = Counter()
    for msg in _current_turn_messages(messages):
        if not isinstance(msg, AIMessage):
            continue
        for call in msg.tool_calls or []:
            sig = (
                str(call.get("name", "")),
                json.dumps(call.get("args", {}), sort_keys=True, default=str),
            )
            counts[sig] += 1
            # Stops stuck tool loops once any identical call repeats _MAX_REPEATED_TOOL_CALLS times
            if counts[sig] >= _MAX_REPEATED_TOOL_CALLS:
                return True
    return False


def _stop_reason_for_state(
    state: AgentState,
) -> Literal["max_steps", "timeout", "repeated_call"] | None:
    # Enforces MAX_STEPS so runaway agent-to-tool loops terminate predictably
    if state.get("steps", 0) >= settings.max_steps:
        return "max_steps"
    # Enforces RUN_TIMEOUT_S wall-clock deadline so slow tool chains cannot hang a turn
    deadline = state.get("deadline", 0.0)
    if deadline > 0.0 and time.time() > deadline:
        return "timeout"
    # Breaks repetitive tool-calling cycles within the current turn
    if _has_repeated_tool_call(state.get("messages", [])):
        return "repeated_call"
    return None


def _build_system_prompt(memories: list[str], summary: str) -> str:
    sections: list[str] = [
        (
            "You are a concise, accurate AI assistant. "
            "Call load_skill before handling a task that matches one of the listed skills. "
            "Use save_memory only for durable user facts or preferences worth keeping across chats."
        )
    ]
    if settings.enable_sandbox:
        sections.append(
            "When verifying code, calculations, or files, use run_python or run_shell in the sandbox."
        )

    skill_list = skills.skills_index()
    if skill_list:
        sections.append(f"## Available Skills\n{skill_list}")

    if memories:
        mem_lines = "\n".join(f"- {fact}" for fact in memories)
        sections.append(f"## User Memories\n{mem_lines}")

    if summary:
        sections.append(f"## Conversation Summary\n{summary}")

    return "\n\n".join(sections)


def _find_summary_split(messages: list[AnyMessage], keep_last: int) -> int | None:
    # Reserves KEEP_LAST_MESSAGES verbatim at the tail of the thread
    keep = max(1, keep_last)
    if len(messages) <= keep:
        return None

    target = len(messages) - keep
    # Walks backward first so the kept window starts on a HumanMessage without shrinking below keep_last
    for idx in range(target, 0, -1):
        if isinstance(messages[idx], HumanMessage):
            return idx
    # Falls back forward if earlier turns contain no split point, still keeping tool pairs intact
    for idx in range(target + 1, len(messages)):
        if isinstance(messages[idx], HumanMessage):
            return idx
    return None


def _format_for_summary(messages: list[AnyMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.type.upper()
        text = _message_text(msg).strip()
        if isinstance(msg, AIMessage) and msg.tool_calls:
            calls = ", ".join(str(tc.get("name", "")) for tc in msg.tool_calls)
            text = f"{text} [tool_calls: {calls}]".strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


# Selects the LLM provider from manual choice or Gemini Decisions routing; never raises
async def router_node(state: AgentState) -> dict[str, Any]:
    try:
        choice = state.get("model_choice", "auto")
        if choice != "auto":
            return {
                "provider": choice,
                "route": {
                    "route": "manual",
                    "confidence": 1.0,
                    "fallback_used": False,
                },
            }

        latest_human = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                latest_human = _message_text(msg)
                break

        # Reads any BYO Gemini key from the per-request ContextVar so keys never enter state
        byo_gemini = models.request_keys.get().get("gemini")
        decision = await router.route(latest_human, byo_gemini_key=byo_gemini)
        return {
            "provider": decision.provider,
            "route": {
                "route": decision.route,
                "confidence": decision.confidence,
                "fallback_used": decision.fallback_used,
            },
        }
    except Exception as exc:
        logger.warning("router_node failed (%s); falling back to %s", exc, settings.default_provider)
        return {
            "provider": settings.default_provider,
            "route": {
                "route": "fallback",
                "confidence": 0.0,
                "fallback_used": True,
            },
        }


# Builds the bounded prompt with skills, memories, and summary, invokes the model, and logs usage
async def agent_node(
    state: AgentState,
    config: RunnableConfig,
    store: BaseStore,
) -> dict[str, Any]:
    user_id = _get_user_id(config)
    memories: list[str] = []
    if store is not None and user_id:
        try:
            # Fetches at most _MEMORY_FETCH_LIMIT memories per turn to keep prompt overhead bounded
            items = await store.asearch(("memories", user_id), limit=_MEMORY_FETCH_LIMIT)
            items_sorted = sorted(
                items,
                key=lambda item: str((item.value or {}).get("created_at", "")),
                reverse=True,
            )
            for item in items_sorted[:_MEMORY_FETCH_LIMIT]:
                fact = str((item.value or {}).get("fact", "")).strip()
                if fact:
                    memories.append(fact)
        except Exception as exc:
            logger.warning("Failed to load user memories for %s: %s", user_id, exc)

    summary = (state.get("summary") or "").strip()
    system_msg = SystemMessage(content=_build_system_prompt(memories, summary))

    raw_messages = state.get("messages", [])
    # Caps conversation history at CONTEXT_MAX_TOKENS while starting cleanly on a HumanMessage
    trimmed = trim_messages(
        raw_messages,
        max_tokens=settings.context_max_tokens,
        strategy="last",
        token_counter=count_tokens_approximately,
        start_on="human",
    )
    if not trimmed and raw_messages:
        # Preserves the latest turn when a single message exceeds CONTEXT_MAX_TOKENS so the call is valid
        trimmed = _current_turn_messages(raw_messages)

    provider = state.get("provider") or settings.default_provider
    writer = _get_stream_writer_safe()
    on_text_delta = (
        (lambda delta: writer({"type": "text", "content": delta}))
        if writer is not None
        else None
    )
    try:
        ai_message, provider_used, failover_used, used_server_key = await models.call_model(
            provider=provider,
            messages=[system_msg, *trimmed],
            tools=get_tools(),
            allow_failover=(state.get("model_choice", "auto") == "auto"),
            deadline=state.get("deadline"),
            on_text_delta=on_text_delta,
        )
    except models.ModelBusy as exc:
        logger.warning("ModelBusy in agent_node (provider=%s): %s", provider, exc.message)
        return {
            "messages": [AIMessage(content=exc.message)],
            "stop_reason": "busy",
        }

    call_tokens = _extract_tokens(ai_message)
    if used_server_key and user_id:
        await usage.record_usage(user_id, calls=1, tokens=call_tokens)

    return {
        "messages": [ai_message],
        "provider": provider_used,
        "steps": state.get("steps", 0) + 1,
        "tokens": state.get("tokens", 0) + call_tokens,
        "failover_used": bool(state.get("failover_used", False) or failover_used),
    }


# Conditional edge after agent_node that routes to busy exit, JSON repair, stop guardrails, tools, or summary
def after_agent(
    state: AgentState,
) -> Literal["busy_end", "repair", "stop", "tools", "summarize"]:
    if state.get("stop_reason") == "busy":
        return "busy_end"

    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage):
        return "summarize"

    last_msg = messages[-1]
    tool_calls = last_msg.tool_calls or []
    invalid_tool_calls = last_msg.invalid_tool_calls or []

    if invalid_tool_calls and not tool_calls:
        # Stops repeated malformed tool JSON once step or wall-clock limits are reached
        if _stop_reason_for_state(state) in ("max_steps", "timeout"):
            return "stop"
        return "repair"

    if tool_calls:
        # Routes to stop_node instead of tools whenever any loop guardrail has tripped
        if _stop_reason_for_state(state) is not None:
            return "stop"
        return "tools"

    return "summarize"


# Feeds JSON-parse errors back as ToolMessages so the model can self-correct invalid tool calls
async def repair_node(state: AgentState) -> dict[str, Any]:
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage):
        return {}

    repair_messages: list[ToolMessage] = []
    for idx, call in enumerate(messages[-1].invalid_tool_calls or []):
        call_id = str(call.get("id") or f"invalid_call_{idx}")
        call_name = call.get("name") or "unknown"
        error_detail = call.get("error")
        content = (
            f"Error: arguments for tool '{call_name}' were not valid JSON. "
            "Retry with a valid JSON object matching the tool schema."
        )
        if error_detail:
            content = f"{content} ({error_detail})"
        repair_messages.append(
            ToolMessage(content=content, tool_call_id=call_id, name=call.get("name"))
        )

    logger.info("Returning %d repair ToolMessage(s) for invalid tool calls", len(repair_messages))
    return {"messages": repair_messages}


# Closes out unexecuted tool calls to keep history valid, then explains why the run halted
async def stop_node(state: AgentState) -> dict[str, Any]:
    reason = _stop_reason_for_state(state) or "max_steps"
    messages = state.get("messages", [])
    new_messages: list[AnyMessage] = []

    if messages and isinstance(messages[-1], AIMessage):
        last_msg = messages[-1]
        for call in last_msg.tool_calls or []:
            new_messages.append(
                ToolMessage(
                    content=f"Not executed: {reason}",
                    tool_call_id=str(call["id"]),
                    name=call.get("name"),
                )
            )
        if not last_msg.tool_calls:
            for idx, call in enumerate(last_msg.invalid_tool_calls or []):
                call_id = call.get("id")
                if call_id:
                    new_messages.append(
                        ToolMessage(
                            content=f"Not executed: {reason}",
                            tool_call_id=str(call_id),
                            name=call.get("name"),
                        )
                    )

    reason_text = _STOP_REASON_TEXT.get(reason, f"of {reason}")
    new_messages.append(
        AIMessage(
            content=f"I stopped this run because {reason_text}. Let me know if you'd like me to continue or narrow the request."
        )
    )
    logger.warning("Stopping agent run: reason=%s steps=%s", reason, state.get("steps"))
    return {"messages": new_messages, "stop_reason": reason}


# Compresses older turns into state.summary once history exceeds SUMMARY_TRIGGER_TOKENS, then finishes
async def summarize_node(state: AgentState) -> dict[str, Any]:
    messages = state.get("messages", [])
    # Only triggers summarization once approximate thread tokens cross SUMMARY_TRIGGER_TOKENS
    if count_tokens_approximately(messages) <= settings.summary_trigger_tokens:
        return {"stop_reason": "done"}

    split_idx = _find_summary_split(messages, settings.keep_last_messages)
    if split_idx is None:
        return {"stop_reason": "done"}

    old_messages = messages[:split_idx]
    transcript = _format_for_summary(old_messages)
    if not transcript:
        return {"stop_reason": "done"}

    existing_summary = (state.get("summary") or "").strip()
    prompt_parts: list[str] = []
    if existing_summary:
        prompt_parts.append(f"Previous summary:\n{existing_summary}")
    prompt_parts.append(f"Messages to incorporate:\n{transcript}")

    try:
        response = await models.call_summary_model(
    [
        SystemMessage(
            content=(
                "Update the conversation summary concisely. Preserve user goals, "
                "important facts, code/file paths, decisions, and open issues."
            )
        ),
        HumanMessage(content="\n\n".join(prompt_parts)),
    ]
)
        if response is None:
            return {"stop_reason": "done"}
        new_summary = _message_text(response).strip()
        if not new_summary:
            logger.warning("Summary model returned empty content; skipping summarization")
            return {"stop_reason": "done"}
    except Exception as exc:
        logger.warning("Summarization failed; skipping (%s)", exc)
        return {"stop_reason": "done"}

    removals = [
        RemoveMessage(id=msg.id)
        for msg in old_messages
        if msg.id is not None
    ]
    extra_tokens = _extract_tokens(response) if isinstance(response, AIMessage) else 0
    logger.info("Summarized %d message(s) into %d-char summary", len(removals), len(new_summary))
    return {
        "summary": new_summary,
        "messages": removals,
        "tokens": state.get("tokens", 0) + extra_tokens,
        "stop_reason": "done",
    }