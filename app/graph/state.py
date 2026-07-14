"""
Shared state passed between every node in the AgentDesk graph.

Kept as a single TypedDict (LangGraph's standard pattern) so each node can
read what it needs and return only the keys it updates — LangGraph merges
partial updates into the running state automatically.
"""
from typing import Any, List, Literal, Optional, TypedDict

Intent = Literal["retrieval", "ticketing", "escalation"]


class AgentState(TypedDict, total=False):
    user_query: str
    intent: Optional[Intent]
    retrieved_chunks: List[dict]
    tool_calls_made: List[dict]
    response: Optional[str]
    # Conversation history in LangChain message form, kept for multi-turn
    # runs when the graph is compiled with a checkpointer.
    messages: List[Any]
