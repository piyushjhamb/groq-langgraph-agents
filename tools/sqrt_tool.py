"""
Square root tool — computes math.sqrt with configurable precision.

Wrapped with LangChain's @tool decorator for use in the agent pipeline.

Design decisions:
- Negative numbers return a structured error (not an exception) so the LLM
  can communicate the error message to the user gracefully.
- Precision is configurable via SQRT_PRECISION env var.
- Input type is float but the implementation defensively handles int/str.
"""

import math
from langchain_core.tools import tool
from config import config


@tool
def sqrt_tool(number: float) -> dict:
    """
    Compute the square root of a number.

    Args:
        number: The number whose square root to compute (must be non-negative).

    Returns:
        A dict containing:
          - original_number: the input value
          - sqrt_result: the computed square root (None on error)
          - status: "success" or "error"
          - message: human-readable result or error description
    """
    # Defensive conversion — Groq may pass int or stringified float
    try:
        num = float(number)
    except (TypeError, ValueError):
        return {
            "original_number": number,
            "sqrt_result": None,
            "status": "error",
            "message": f"Invalid input: '{number}' cannot be converted to a number.",
        }

    if math.isnan(num):
        return {
            "original_number": number,
            "sqrt_result": None,
            "status": "error",
            "message": "Input is NaN (not a number). Please provide a valid numeric value.",
        }

    if num < 0:
        return {
            "original_number": num,
            "sqrt_result": None,
            "status": "error",
            "message": (
                f"Cannot compute the square root of a negative number ({num}). "
                "The square root of a negative number is a complex number (e.g. √-1 = i). "
                "Please provide a non-negative number."
            ),
        }

    result = round(math.sqrt(num), config.SQRT_PRECISION)

    return {
        "original_number": num,
        "sqrt_result": result,
        "status": "success",
        "message": f"√{num} = {result}",
    }
