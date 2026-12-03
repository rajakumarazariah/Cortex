# app/agent/tools.py
from datetime import datetime, timezone
import logging
from typing import Annotated
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedStore
from langgraph.store.base import BaseStore

from app import skills
from app.config import settings
from app.sandbox.docker_sandbox import get_sandbox

logger = logging.getLogger(__name__)


def _truncate(text: str) -> str:
    # Caps tool output at MAX_TOOL_OUTPUT_CHARS so large outputs cannot bloat graph state
    limit = max(0, settings.max_tool_output_chars)
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}...[truncated {omitted} chars]"


def _get_user_id(config: RunnableConfig) -> str:
    configurable = config.get("configurable") or {}
    raw_user_id = configurable.get("user_id")
    if raw_user_id is None or not str(raw_user_id).strip():
        raise ValueError("Missing user_id in runnable config")
    return str(raw_user_id).strip()


@tool
async def run_python(code: str, config: RunnableConfig) -> str:
    """Execute Python 3.12 code in the user's isolated Docker sandbox.

    Use print(...) for any values you want to inspect. Files written under
    /workspace persist across commands in the same session, and network access
    is disabled.

    Args:
        code: Python source code to run via `python3 -`.
    """
    try:
        if not code.strip():
            return "ERROR: code cannot be empty."
        user_id = _get_user_id(config)
        sandbox = await get_sandbox(user_id)
        output = await sandbox.run("python3 -", stdin=code)
        return _truncate(output)
    except Exception as exc:
        logger.warning("run_python failed: %s", exc)
        return _truncate(f"ERROR: {exc}")


@tool
async def run_shell(command: str, config: RunnableConfig) -> str:
    """Execute a shell command in the user's isolated Docker sandbox.

    Runs inside /workspace via `/bin/sh -c` with no network access. Use this to
    inspect files, run scripts, or check workspace outputs.

    Args:
        command: Shell command string to execute.
    """
    try:
        if not command.strip():
            return "ERROR: command cannot be empty."
        user_id = _get_user_id(config)
        sandbox = await get_sandbox(user_id)
        output = await sandbox.run(command)
        return _truncate(output)
    except Exception as exc:
        logger.warning("run_shell failed: %s", exc)
        return _truncate(f"ERROR: {exc}")


@tool
async def save_memory(
    fact: str,
    config: RunnableConfig,
    store: Annotated[BaseStore, InjectedStore()],
) -> str:
    """Save a durable user fact or preference to long-term memory.

    Use this only for lasting user preferences, background, or facts worth
    remembering across future conversations—not temporary task details.

    Args:
        fact: Concise statement of the fact or preference to remember.
    """
    try:
        cleaned = fact.strip()
        if not cleaned:
            return "ERROR: fact cannot be empty."
        if store is None:
            return "ERROR: memory store is not configured."
        user_id = _get_user_id(config)
        memory_id = str(uuid4())
        await store.aput(
            ("memories", user_id),
            memory_id,
            {
                "fact": cleaned,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        logger.info("Saved memory %s for user %s", memory_id, user_id)
        return _truncate(f"Saved memory ({memory_id}): {cleaned}")
    except Exception as exc:
        logger.warning("save_memory failed: %s", exc)
        return _truncate(f"ERROR: {exc}")


@tool
def load_skill(name: str) -> str:
    """Load the full instructions for a named skill from the skill registry.

    Call this before performing a task that matches one of the skills listed in
    the system prompt.

    Args:
        name: Exact skill name from the skills index (for example "data-analysis").
    """
    try:
        if not name.strip():
            return "ERROR: skill name cannot be empty."
        return _truncate(skills.load_skill_text(name))
    except Exception as exc:
        logger.warning("load_skill failed for %r: %s", name, exc)
        return _truncate(f"ERROR: {exc}")


def get_tools() -> list[BaseTool]:
    """Return active agent tools, omitting sandbox tools when ENABLE_SANDBOX is false."""
    tools: list[BaseTool] = [save_memory, load_skill]
    # Excludes sandbox execution tools when ENABLE_SANDBOX is disabled in settings
    if settings.enable_sandbox:
        tools = [run_python, run_shell, *tools]
    return tools