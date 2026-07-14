"""
Wires the AgentDesk state machine:

                        ┌──────────────┐
                        │  supervisor  │
                        └──────┬───────┘
                 ┌─────────────┼─────────────┐
                 ▼             ▼             ▼
           ┌──────────┐ ┌──────────┐ ┌────────────┐
           │retrieval │ │ticketing │ │escalation  │
           └────┬─────┘ └────┬─────┘ └─────┬──────┘
                 ▼             ▼             ▼
                       END (response ready)

The supervisor classifies intent once per turn; each specialist owns its
own tool-calling and returns a final `response` for that turn.
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.graph.nodes import (
    escalation_node,
    retrieval_node,
    route_from_supervisor,
    supervisor_node,
    ticketing_node,
)
from app.graph.state import AgentState


def build_graph(with_memory: bool = True):
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("ticketing", ticketing_node)
    graph.add_node("escalation", escalation_node)

    graph.set_entry_point("supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "retrieval": "retrieval",
            "ticketing": "ticketing",
            "escalation": "escalation",
        },
    )
    graph.add_edge("retrieval", END)
    graph.add_edge("ticketing", END)
    graph.add_edge("escalation", END)

    if with_memory:
        return graph.compile(checkpointer=MemorySaver())
    return graph.compile()
