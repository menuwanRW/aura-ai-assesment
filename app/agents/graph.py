"""LangGraph assembly.

  START -> guard_input --(blocked)--> finalize
              |
         load_memory -> supervisor -> { retrieval_agent | research_agent (RLM) | tool_agent | response_agent }
                          ^  each worker returns to the router (next_hop) -> next planned step, hitl_approval, or response
         tool_agent -> hitl_approval (interrupt, only for write/admin tools) -> back to router
         response_agent -> validator --(retry<=1)--> response_agent
                                     \\--> memory_update -> finalize -> END
Checkpointer is required for interrupt()/resume; one thread per turn (conversation memory lives in MemoryManager)."""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents import nodes as n
from app.agents.state import AgentState

HOPS = {"retrieval": "retrieval_agent", "research": "research_agent", "tools": "tool_agent",
        "hitl": "hitl_approval", "response": "response_agent"}


def build_graph():
    g = StateGraph(AgentState)
    for name in ["guard_input", "load_memory", "supervisor", "retrieval_agent", "research_agent", "tool_agent",
                 "hitl_approval", "response_agent", "validator", "memory_update", "finalize"]:
        g.add_node(name, getattr(n, name))
    g.add_edge(START, "guard_input")
    g.add_conditional_edges("guard_input", lambda s: "finalize" if s.get("blocked") else "load_memory",
                            {"finalize": "finalize", "load_memory": "load_memory"})
    g.add_edge("load_memory", "supervisor")
    for worker in ["supervisor", "retrieval_agent", "research_agent", "tool_agent", "hitl_approval"]:
        g.add_conditional_edges(worker, n.next_hop, HOPS)
    g.add_edge("response_agent", "validator")
    g.add_conditional_edges("validator", n.after_validation, {"retry": "response_agent", "done": "memory_update"})
    g.add_edge("memory_update", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=MemorySaver())
