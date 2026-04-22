"""
Input validation and sanitization utilities.

Validates and cleans user input before it reaches tools or the LLM.
All tool inputs should pass through these functions to prevent malformed
data from reaching downstream components.
"""

import re
from typing import Any, Optional, Tuple


def validate_text_input(text: Any) -> Tuple[bool, Optional[str]]:
    """
    Validate text input for the Vowel Review Agent.

    Returns:
        (is_valid: bool, error_message: Optional[str])
    """
    if text is None:
        return False, "Input cannot be None."

    if not isinstance(text, str):
        return False, f"Expected a string, got {type(text).__name__}."

    if not text.strip():
        return False, "Input is empty or contains only whitespace."

    return True, None


def validate_numeric_input(value: Any) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Validate numeric input for the Square Root Agent.

    Returns:
        (is_valid: bool, error_message: Optional[str], parsed_value: Optional[float])
    """
    if value is None:
        return False, "Input cannot be None.", None

    if isinstance(value, bool):
        return False, "Boolean values are not valid numeric input.", None

    if isinstance(value, (int, float)):
        return True, None, float(value)

    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return False, "Numeric input is empty.", None
        try:
            parsed = float(cleaned)
            return True, None, parsed
        except ValueError:
            return False, f"'{cleaned}' is not a valid number.", None

    return False, f"Unsupported input type: {type(value).__name__}.", None


def sanitize_text(text: str) -> str:
    """
    Remove control characters from text before passing to tools.
    Preserves printable characters, spaces, tabs, and newlines.
    """
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
