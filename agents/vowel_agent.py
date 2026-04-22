"""
Agent 1: Vowel Review Agent — LangGraph node.

Validates input, runs the agent loop with vowelfinder, and
returns state updates for the shared AgentState.
"""

from agents.base import run_agent
from prompts.vowel_prompt import VOWEL_AGENT_SYSTEM_PROMPT
from state import AgentState
from tools.vowel_finder import vowelfinder
from utils.logger import get_logger
from utils.validators import sanitize_text, validate_text_input

logger = get_logger(__name__)


def vowel_agent_node(state: AgentState) -> dict:
    """LangGraph node for the Vowel Review Agent."""
    user_input = state.get("user_input", "")
    logger.info(f"Vowel Agent activated | input: {repr(user_input[:80])}")

    # Input validation — catch bad input before hitting the LLM
    is_valid, error_msg = validate_text_input(user_input)
    if not is_valid:
        logger.warning(f"Vowel Agent: invalid input — {error_msg}")
        return {
            "agent_selected": "vowel_agent",
            "tool_input": user_input,
            "tool_output": None,
            "final_response": (
                f"I cannot analyze the text: {error_msg} "
                "Please provide some text for vowel analysis."
            ),
            "error": error_msg,
        }

    # Sanitize before passing to tools/LLM
    clean_input = sanitize_text(user_input)

    try:
        final_response, tool_output, messages = run_agent(
            system_prompt=VOWEL_AGENT_SYSTEM_PROMPT,
            user_input=clean_input,
            tools=[vowelfinder],
            agent_name="VowelAgent",
        )
        return {
            "agent_selected": "vowel_agent",
            "tool_input": clean_input,
            "tool_output": tool_output,
            "final_response": final_response,
            "error": None,
            "messages": messages,
        }

    except Exception as exc:
        logger.error(f"Vowel Agent error: {exc}")
        return {
            "agent_selected": "vowel_agent",
            "tool_input": user_input,
            "tool_output": None,
            "final_response": (
                "An error occurred while analyzing your text. "
                "Please check your API key and try again."
            ),
            "error": str(exc),
        }
