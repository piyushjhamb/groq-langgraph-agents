"""
Non-agent graph nodes: input processor, response formatter, error handler.

These are lightweight nodes that handle flow control, not LLM reasoning.
Keeping them separate from the agent nodes makes the graph topology clear.
"""

from graph.router import detect_intent
from state import AgentState
from utils.logger import get_logger

logger = get_logger(__name__)


def input_processor_node(state: AgentState) -> dict:
    """
    Entry node: validates, logs, and classifies incoming user input.
    Sets the `intent` field that drives the conditional routing edge.
    """
    user_input = state.get("user_input", "")
    logger.info(f"Input received: {repr(user_input[:100])}")

    intent = detect_intent(user_input)
    logger.info(f"Routing decision: intent={intent!r}")

    return {
        "intent": intent,
        "error": None,  # reset any error from a previous run
    }


def response_formatter_node(state: AgentState) -> dict:
    """
    Final formatting node — currently a pass-through.

    Extend this node to add response post-processing:
    markdown rendering, logging to an audit trail, etc.
    """
    agent = state.get("agent_selected", "unknown")
    response = state.get("final_response", "")
    tool_output = state.get("tool_output")

    logger.info(
        f"Response ready | agent={agent} | "
        f"tool_output={'yes' if tool_output else 'no'} | "
        f"response_len={len(response)}"
    )
    return {}  # no state changes — fields already set by the agent node


def error_handler_node(state: AgentState) -> dict:
    """
    Error / unknown-intent handler.
    Returns a user-friendly message without crashing the graph.
    """
    intent = state.get("intent", "unknown")
    error = state.get("error")
    user_input = state.get("user_input", "").strip()

    logger.warning(f"Error handler reached | intent={intent} | error={error}")

    if not user_input:
        message = (
            "I received an empty request. Please provide:\n"
            "  • Some text to analyze for vowels (e.g. 'OpenAI is amazing'), OR\n"
            "  • A number to find its square root (e.g. '49')"
        )
    elif error:
        message = (
            f"Something went wrong: {error}\n"
            "Please try again or rephrase your request."
        )
    else:
        message = (
            "I couldn't determine what you'd like me to do.\n"
            "  • For vowel analysis: provide any text\n"
            "  • For square root: provide a number or say 'square root of <N>'"
        )

    return {
        "agent_selected": "error_handler",
        "final_response": message,
    }
