"""
Base agent runner — shared LLM + tool-calling loop used by both agents.

Implements the core ReAct-style loop:
  1. Call LLM with system prompt + user message + bound tools
  2. If the LLM makes tool calls → execute them, append results, loop
  3. If the LLM returns plain text → that's the final response

The loop is capped at MAX_ITERATIONS to prevent runaway chains.
All tool results are logged for observability.
"""

from typing import Any, List, Tuple

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from config import config
from utils.logger import get_logger

logger = get_logger(__name__)

MAX_ITERATIONS = 5  # max LLM calls per agent turn


def get_llm() -> ChatGroq:
    """Create a ChatGroq instance with config-driven settings."""
    return ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        timeout=config.TIMEOUT,
        max_retries=config.MAX_RETRIES,
    )


def run_agent(
    system_prompt: str,
    user_input: str,
    tools: List,
    agent_name: str,
) -> Tuple[str, Any, list]:
    """
    Run the LLM → tool call → LLM loop for one agent turn.

    Args:
        system_prompt: The agent's dedicated system instructions.
        user_input:    The user's raw input string.
        tools:         List of LangChain @tool functions this agent may call.
        agent_name:    Name used in log messages.

    Returns:
        (final_response: str, tool_output: Any, messages: list)
        tool_output is the last tool result dict (or None if no tool was called).
    """
    llm = get_llm()
    llm_with_tools = llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    messages: list = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]

    tool_output: Any = None
    final_response: str = ""

    for iteration in range(MAX_ITERATIONS):
        logger.debug(f"[{agent_name}] LLM call #{iteration + 1}")

        try:
            response: AIMessage = llm_with_tools.invoke(messages)
        except Exception as exc:
            logger.error(f"[{agent_name}] LLM call failed: {exc}")
            raise

        messages.append(response)

        # No tool calls → final text answer, we're done
        if not response.tool_calls:
            final_response = response.content or ""
            logger.info(f"[{agent_name}] Final response ready after {iteration + 1} LLM call(s)")
            break

        # Execute each tool call and append results
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]

            logger.info(f"[{agent_name}] Tool invoked: {tool_name}({tool_args})")

            tool_fn = tool_map.get(tool_name)
            if tool_fn is None:
                result = f"Error: tool '{tool_name}' is not available to this agent."
                logger.error(f"[{agent_name}] Unknown tool requested: {tool_name}")
            else:
                try:
                    result = tool_fn.invoke(tool_args)
                    tool_output = result
                    logger.info(f"[{agent_name}] Tool result: {result}")
                except Exception as exc:
                    result = f"Tool execution error: {type(exc).__name__}: {exc}"
                    logger.error(f"[{agent_name}] Tool '{tool_name}' raised: {exc}")

            messages.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"])
            )
    else:
        # Loop exhausted without a final text response
        logger.warning(f"[{agent_name}] Reached max iterations ({MAX_ITERATIONS})")
        final_response = (
            f"Reached the maximum reasoning steps ({MAX_ITERATIONS}). "
            "Please try a simpler or more specific request."
        )

    return final_response, tool_output, messages
