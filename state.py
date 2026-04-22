"""
LangGraph shared state schema.

Every node in the graph reads from and writes to this TypedDict.
The `messages` field uses `add_messages` — a LangGraph reducer that
appends new messages rather than replacing the list on each update.

State transitions are fully traceable: each node returns only the fields
it updates, and LangGraph merges them into the shared state.
"""

from typing import TypedDict, Optional, Any, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # Raw input from the user
    user_input: str

    # Routing decision: "vowel" | "sqrt" | "error" | "unknown"
    intent: str

    # Name of the agent that handled the request
    agent_selected: str

    # What was passed into the tool
    tool_input: Any

    # Structured output returned by the tool
    tool_output: Any

    # Final response string shown to the user
    final_response: str

    # Error message (None if no error)
    error: Optional[str]

    # LangChain message history — add_messages appends instead of replacing
    messages: Annotated[list, add_messages]
