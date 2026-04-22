"""
LangGraph workflow definition — the full agent graph.

Graph topology:
                          ┌--- vowel_agent ---┐
  START -> input_processor -┤                   ├-> response_formatter -> END
                          ├--- sqrt_agent  ---┘
                          └--- error_handler ---------------------------> END

Adding a new agent:
  1. Create agents/my_agent.py with a node function
  2. Add it to graph.add_node()
  3. Add an intent key to the conditional_edges map in build_graph()
  4. Add the corresponding routing rule to graph/router.py
"""

from agents.sqrt_agent import sqrt_agent_node
from agents.vowel_agent import vowel_agent_node
from graph.nodes import error_handler_node, input_processor_node, response_formatter_node
from graph.router import route_intent
from langgraph.graph import END, StateGraph
from state import AgentState
from utils.logger import get_logger

logger = get_logger(__name__)


def build_graph():
    """
    Construct and compile the LangGraph StateGraph.

    Returns a compiled graph that can be invoked with an initial AgentState.
    """
    graph = StateGraph(AgentState)

    # -- Register nodes --------------------------------------------------------
    graph.add_node("input_processor", input_processor_node)
    graph.add_node("vowel_agent", vowel_agent_node)
    graph.add_node("sqrt_agent", sqrt_agent_node)
    graph.add_node("response_formatter", response_formatter_node)
    graph.add_node("error_handler", error_handler_node)

    # -- Entry point -----------------------------------------------------------
    graph.set_entry_point("input_processor")

    # -- Conditional routing: intent -> agent -----------------------------------
    graph.add_conditional_edges(
        "input_processor",
        route_intent,           # reads state["intent"]
        {
            "vowel":   "vowel_agent",
            "sqrt":    "sqrt_agent",
            "error":   "error_handler",
            "unknown": "error_handler",
        },
    )

    # -- Agent nodes -> formatter -----------------------------------------------
    graph.add_edge("vowel_agent", "response_formatter")
    graph.add_edge("sqrt_agent",  "response_formatter")

    # -- Terminal edges --------------------------------------------------------
    graph.add_edge("response_formatter", END)
    graph.add_edge("error_handler",      END)

    app = graph.compile()
    logger.info("LangGraph workflow compiled — nodes: input_processor, router, vowel_agent, sqrt_agent, error_handler, response_formatter")
    return app
