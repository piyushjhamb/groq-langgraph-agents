"""
Agent 2: Square Root Agent — LangGraph node.

The LLM is responsible for extracting the number from natural-language
input (e.g. "what is the square root of 144?") before calling sqrt_tool.
Input validation for clearly-empty input happens here; numeric validation
is delegated to the tool itself.
"""

from agents.base import run_agent
from prompts.sqrt_prompt import SQRT_AGENT_SYSTEM_PROMPT
from state import AgentState
from tools.sqrt_tool import sqrt_tool
from utils.logger import get_logger
from utils.validators import sanitize_text, validate_text_input

logger = get_logger(__name__)


def sqrt_agent_node(state: AgentState) -> dict:
    """LangGraph node for the Square Root Agent."""
    user_input = state.get("user_input", "")
    logger.info(f"Sqrt Agent activated | input: {repr(user_input[:80])}")

    # At minimum, require non-empty input
    is_valid, error_msg = validate_text_input(user_input)
    if not is_valid:
        logger.warning(f"Sqrt Agent: invalid input — {error_msg}")
        return {
            "agent_selected": "sqrt_agent",
            "tool_input": user_input,
            "tool_output": None,
            "final_response": (
                f"I cannot process the request: {error_msg} "
                "Please provide a number for square root calculation."
            ),
            "error": error_msg,
        }

    clean_input = sanitize_text(user_input)

    try:
        final_response, tool_output, messages = run_agent(
            system_prompt=SQRT_AGENT_SYSTEM_PROMPT,
            user_input=clean_input,
            tools=[sqrt_tool],
            agent_name="SqrtAgent",
        )
        return {
            "agent_selected": "sqrt_agent",
            "tool_input": clean_input,
            "tool_output": tool_output,
            "final_response": final_response,
            "error": None,
            "messages": messages,
        }

    except Exception as exc:
        logger.error(f"Sqrt Agent error: {exc}")
        return {
            "agent_selected": "sqrt_agent",
            "tool_input": user_input,
            "tool_output": None,
            "final_response": (
                "An error occurred during square root calculation. "
                "Please check your API key and try again."
            ),
            "error": str(exc),
        }
