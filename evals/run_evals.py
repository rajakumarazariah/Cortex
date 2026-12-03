# evals/run_evals.py
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.memory import InMemoryStore

from app import usage
from app.agent.graph import build_graph
from app.agent.state import ModelChoice
from app.config import settings
from app.sandbox import docker_sandbox as sandbox

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_EVALS_DIR = Path(__file__).resolve().parent
_DEFAULT_TASKS_PATH = _EVALS_DIR / "tasks.json"
_DEFAULT_RESULTS_PATH = _EVALS_DIR / "results.jsonl"
_DEFAULT_SUMMARY_PATH = _EVALS_DIR / "results.md"

# Uses a synthetic user ID so sandbox containers and store namespaces stay isolated from real users
_EVAL_USER_ID = "eval-user"
# Caps retries when a provider rate limiter returns stop_reason="busy" on free-tier RPM ceilings
_MAX_BUSY_RETRIES = 3
# Hard LangGraph transition backstop aligned with app/main.py above MAX_STEPS
_GRAPH_RECURSION_LIMIT = settings.max_steps * 4 + 5
# Extracts retry-after seconds from ModelBusy text returned by agent_node
_RETRY_AFTER_RE = re.compile(r"(\d+)\s+second")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run harness-chat evaluations.")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["groq", "gemini", "auto"],
        choices=["groq", "gemini", "auto"],
        help="Providers/modes to evaluate (default: groq gemini auto).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=12,
        help="Maximum number of tasks from tasks.json to run (default: 12).",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=_DEFAULT_TASKS_PATH,
        help="Path to tasks JSON file.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=_DEFAULT_RESULTS_PATH,
        help="Path to appendable JSONL results file.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=_DEFAULT_SUMMARY_PATH,
        help="Path to output Markdown summary report.",
    )
    return parser.parse_args()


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


def _final_assistant_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return _message_text(msg).strip()
    return ""


def _extract_retry_after(text: str) -> int:
    match = _RETRY_AFTER_RE.search(text)
    if match:
        return max(1, int(match.group(1)))
    return max(1, math.ceil(60.0 / max(1, settings.rpm_limit)))


def _load_tasks(path: Path, limit: int) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return raw[: max(0, limit)]


def _load_completed(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return completed

    with path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
                key = (str(record["provider"]), str(record["task_id"]))
                completed[key] = record
            except Exception as exc:
                logger.warning("Skipping malformed line %d in %s: %s", line_num, path, exc)
    return completed


def _append_result(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
        fh.flush()


async def _eval_pair(
    graph: CompiledStateGraph,
    provider: ModelChoice,
    task: dict[str, Any],
) -> dict[str, Any]:
    task_id = str(task["id"])
    task_type = str(task["type"])
    pattern = re.compile(str(task["expected_regex"]), re.IGNORECASE | re.MULTILINE)

    busy_count = 0
    total_latency_ms = 0
    steps = 0
    stop_reason = "error"
    failover_used = False
    route_label: str | None = None
    provider_used = provider if provider != "auto" else settings.default_provider
    tokens = 0
    final_text = ""

    # Retries on stop_reason="busy" up to _MAX_BUSY_RETRIES while keeping provider RPM limiters active
    for attempt in range(_MAX_BUSY_RETRIES + 1):
        # Assigns a fresh thread_id per run so checkpointer history never leaks across tasks
        run_config: RunnableConfig = {
            "configurable": {
                "thread_id": f"eval-{provider}-{task_id}-{uuid4().hex[:8]}",
                "user_id": _EVAL_USER_ID,
            },
            "recursion_limit": _GRAPH_RECURSION_LIMIT,
        }
        graph_input: dict[str, Any] = {
            "messages": [HumanMessage(content=str(task["prompt"]))],
            "model_choice": provider,
            "provider": "",
            "route": {},
            "steps": 0,
            "deadline": time.time() + settings.run_timeout_s,
            "stop_reason": None,
            "failover_used": False,
            "tokens": 0,
        }

        start_mono = time.monotonic()
        try:
            final_state = await graph.ainvoke(graph_input, config=run_config)
        except Exception as exc:
            total_latency_ms += int((time.monotonic() - start_mono) * 1000)
            stop_reason = "error"
            logger.exception("Eval failed for (%s, %s): %s", provider, task_id, exc)
            break

        total_latency_ms += int((time.monotonic() - start_mono) * 1000)
        steps = int(final_state.get("steps", 0))
        stop_reason = str(final_state.get("stop_reason") or "done")
        failover_used = bool(final_state.get("failover_used", False))
        provider_used = str(final_state.get("provider") or provider_used)
        tokens = int(final_state.get("tokens", 0))
        route_info = final_state.get("route") or {}
        raw_route = route_info.get("route")
        route_label = str(raw_route) if raw_route is not None else None
        final_text = _final_assistant_text(final_state.get("messages", []))

        if stop_reason != "busy":
            break

        busy_count += 1
        if attempt < _MAX_BUSY_RETRIES:
            wait_s = _extract_retry_after(final_text)
            logger.info(
                "Provider busy on (%s, %s) [attempt %d/%d]; sleeping %ds",
                provider,
                task_id,
                attempt + 1,
                _MAX_BUSY_RETRIES + 1,
                wait_s,
            )
            await asyncio.sleep(wait_s)

    passed = stop_reason != "busy" and stop_reason != "error" and bool(pattern.search(final_text))
    router_accurate: bool | None = (route_label == task_type) if provider == "auto" else None

    return {
        "provider": provider,
        "task_id": task_id,
        "task_type": task_type,
        "passed": passed,
        "steps": steps,
        "latency_ms": total_latency_ms,
        "stop_reason": stop_reason,
        "failover_used": failover_used,
        "busy": busy_count,
        "route": route_label,
        "router_accurate": router_accurate,
        "provider_used": provider_used,
        "tokens": tokens,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _write_markdown_summary(
    path: Path,
    providers: list[str],
    tasks: list[dict[str, Any]],
    records_by_key: dict[tuple[str, str], dict[str, Any]],
) -> None:
    task_order = [str(t["id"]) for t in tasks]
    lines: list[str] = [
        "# harness-chat Evaluation Results",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]

    for provider in providers:
        rows = [
            records_by_key[(provider, tid)]
            for tid in task_order
            if (provider, tid) in records_by_key
        ]
        lines.append(f"## Provider: `{provider}`")
        lines.append("")

        if not rows:
            lines.append("_No results recorded._")
            lines.append("")
            continue

        is_auto = provider == "auto"
        if is_auto:
            lines.append(
                "| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy | Route | Router Accurate |"
            )
            lines.append("| --- | --- | :---: | :---: | ---: | --- | :---: | :---: | --- | :---: |")
        else:
            lines.append(
                "| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy |"
            )
            lines.append("| --- | --- | :---: | :---: | ---: | --- | :---: | :---: |")

        for row in rows:
            pass_mark = "PASS" if row.get("passed") else "FAIL"
            fo_mark = "yes" if row.get("failover_used") else "no"
            base_cols = (
                f"| `{row['task_id']}` | {row['task_type']} | {pass_mark} | "
                f"{row['steps']} | {row['latency_ms']} | {row['stop_reason']} | "
                f"{fo_mark} | {row['busy']} |"
            )
            if is_auto:
                acc = row.get("router_accurate")
                acc_str = "yes" if acc is True else ("no" if acc is False else "n/a")
                route_str = row.get("route") or "n/a"
                lines.append(f"{base_cols} {route_str} | {acc_str} |")
            else:
                lines.append(base_cols)

        passed_count = sum(1 for r in rows if r.get("passed"))
        avg_latency = round(sum(int(r.get("latency_ms", 0)) for r in rows) / len(rows))
        total_busy = sum(int(r.get("busy", 0)) for r in rows)
        total_failovers = sum(1 for r in rows if r.get("failover_used"))
        summary_parts = [
            f"**Pass rate:** {passed_count}/{len(rows)} ({passed_count / len(rows):.0%})",
            f"**Avg latency:** {avg_latency} ms",
            f"**Failovers:** {total_failovers}",
            f"**Busy count:** {total_busy}",
        ]
        if is_auto:
            routed = [r for r in rows if r.get("router_accurate") is not None]
            if routed:
                acc_count = sum(1 for r in routed if r.get("router_accurate") is True)
                summary_parts.append(
                    f"**Router accuracy:** {acc_count}/{len(routed)} ({acc_count / len(routed):.0%})"
                )

        lines.append("")
        lines.append(" · ".join(summary_parts))
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


async def _cleanup_eval_sandbox() -> None:
    sb = sandbox._sandboxes.pop(_EVAL_USER_ID, None)
    if sb is not None:
        async with sb._lock:
            await sb._remove_locked()


async def _main() -> None:
    args = _parse_args()
    tasks = _load_tasks(args.tasks, args.limit)
    completed = _load_completed(args.results)

    if not settings.enable_sandbox:
        logger.warning("ENABLE_SANDBOX is false; tools and hard tasks will fail without sandbox tools.")

    # Bypasses Postgres quota tracking in agent_node while leaving provider RPM limiters active
    async def _noop_record_usage(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    usage.record_usage = _noop_record_usage  # type: ignore[assignment]

    # Uses in-memory persistence instead of Neon Postgres for isolated, repeatable eval runs
    graph = build_graph(checkpointer=InMemorySaver(), store=InMemoryStore())

    try:
        for provider in args.providers:
            for task in tasks:
                task_id = str(task["id"])
                key = (provider, task_id)
                if key in completed:
                    logger.info("Skipping completed pair (%s, %s)", provider, task_id)
                    continue

                logger.info("Running (%s, %s) [type=%s]...", provider, task_id, task["type"])
                record = await _eval_pair(graph, provider, task)
                _append_result(args.results, record)
                completed[key] = record
                logger.info(
                    "Finished (%s, %s): passed=%s steps=%d latency=%dms stop=%s busy=%d route=%s",
                    provider,
                    task_id,
                    record["passed"],
                    record["steps"],
                    record["latency_ms"],
                    record["stop_reason"],
                    record["busy"],
                    record["route"],
                )
    finally:
        await _cleanup_eval_sandbox()

    _write_markdown_summary(args.summary, args.providers, tasks, completed)
    logger.info("Wrote Markdown summary to %s", args.summary)


if __name__ == "__main__":
    asyncio.run(_main())