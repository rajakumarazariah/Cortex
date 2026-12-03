# app/agent/graph.py
"""LangGraph StateGraph wiring for harness-chat.

Graph topology:

    START
      |
      v
  +--------+
  | router |
  +---+----+
      |
      v
  +-------+ <--------------------------------+
  | agent |                                  |
  +---+---+                                  |
      | (after_agent)                        |
      +-- "tools" -----> [tools] ------------+
      +-- "repair" ----> [repair] -----------+
      +-- "stop" ------> [stop] -------> END
      +-- "summarize" -> [summarize] --> END
      +-- "busy_end" ------------------> END
"""

from __future__ import annotations

import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore

from app.agent.nodes import (
    after_agent,
    agent_node,
    repair_node,
    router_node,
    stop_node,
    summarize_node,
)
from app.agent.state import AgentState
from app.agent.tools import get_tools

logger = logging.getLogger(__name__)


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph:
    """Build and compile the explicit harness-chat agent StateGraph."""
    builder = StateGraph(AgentState)
    tools = get_tools()

    # Selects groq or gemini once per turn from manual choice or the Decisions API
    builder.add_node("router", router_node)
    # Builds the bounded prompt with skills/memories/summary and calls the chosen LLM
    builder.add_node("agent", agent_node)
    # Runs tool calls and catches tool exceptions as ToolMessages so the model can recover
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    # Feeds JSON-parse error ToolMessages back so the model can fix malformed tool args
    builder.add_node("repair", repair_node)
    # Closes dangling tool calls and explains why a step, timeout, or loop guardrail tripped
    builder.add_node("stop", stop_node)
    # Compresses older turns into state.summary once thread tokens pass SUMMARY_TRIGGER_TOKENS
    builder.add_node("summarize", summarize_node)

    # Enters every turn at router so provider selection runs before the agent loop
    builder.add_edge(START, "router")
    # Hands the selected provider immediately to agent_node
    builder.add_edge("router", "agent")
    # Branches after each model call to tools, JSON repair, stop guardrails, summary, or busy exit
    builder.add_conditional_edges(
        "agent",
        after_agent,
        {
            "tools": "tools",
            "repair": "repair",
            "stop": "stop",
            "summarize": "summarize",
            "busy_end": END,
        },
    )
    # Returns tool outputs to agent so it can continue reasoning or produce a final answer
    builder.add_edge("tools", "agent")
    # Returns invalid-JSON repair ToolMessages to agent so it can retry the tool call
    builder.add_edge("repair", "agent")
    # Ends the run after stop_node writes its guardrail explanation
    builder.add_edge("stop", END)
    # Ends the run after summarize_node completes optional history compression
    builder.add_edge("summarize", END)

    # Persists per-thread checkpoints and injects the cross-thread memory Store into nodes/tools
    graph = builder.compile(checkpointer=checkpointer, store=store)
    logger.info(
        "Compiled harness-chat graph (tools=%d, checkpointer=%s, store=%s)",
        len(tools),
        type(checkpointer).__name__ if checkpointer is not None else "none",
        type(store).__name__ if store is not None else "none",
    )
    return graph


def get_mermaid_diagram(graph: CompiledStateGraph | None = None) -> str:
    """Return a Mermaid flowchart string of the compiled graph for the README."""
    compiled = graph if graph is not None else build_graph()
    return compiled.get_graph().draw_mermaid()