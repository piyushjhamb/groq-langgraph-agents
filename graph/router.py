"""
Router — determines which agent should handle the user's request.

Strategy: hybrid rule-based detection (fast, no LLM cost) with clear
priority ordering:
  1. Empty/whitespace input -> error
  2. Pure numeric string -> sqrt agent
  3. Explicit sqrt keyword -> sqrt agent
  4. Explicit vowel keyword -> vowel agent
  5. Number embedded in sqrt-phrased sentence -> sqrt agent
  6. Default -> vowel agent (most general case for text input)

This keeps routing decisions deterministic and traceable.
Extend SQRT_KEYWORDS / VOWEL_KEYWORDS to add new intent signals.
"""

import re
from typing import Literal

from utils.logger import get_logger

logger = get_logger(__name__)

Intent = Literal["vowel", "sqrt", "error", "unknown"]

# Explicit sqrt intent signals
SQRT_KEYWORDS = frozenset([
    "sqrt", "square root", "square-root", "root of", "√",
    "find the root", "compute root", "calculate root",
])

# Explicit vowel intent signals
VOWEL_KEYWORDS = frozenset([
    "vowel", "vowels", "vowelfinder", "find vowel", "count vowel",
    "analyze vowel", "analyse vowel", "identify vowel",
])

# Pattern: "square root of <number>" or "sqrt <number>"
_SQRT_PATTERN = re.compile(
    r"(square[\s\-]?root|sqrt|root)\s+(?:of\s+)?(-?\d+\.?\d*)",
    re.IGNORECASE,
)


def detect_intent(user_input: str) -> Intent:
    """
    Classify the user's intent from their raw input.

    Returns:
        "vowel" | "sqrt" | "error" | "unknown"
    """
    if not user_input or not user_input.strip():
        logger.warning("Router: empty input -> intent=error")
        return "error"

    text = user_input.strip()
    lower = text.lower()

    # Rule 1: Pure number (int, float, or negative) -> sqrt
    try:
        float(text)
        logger.info(f"Router: pure numeric '{text}' -> intent=sqrt")
        return "sqrt"
    except ValueError:
        pass

    # Rule 2: Explicit sqrt keyword
    if any(kw in lower for kw in SQRT_KEYWORDS):
        logger.info(f"Router: sqrt keyword in '{text[:60]}' -> intent=sqrt")
        return "sqrt"

    # Rule 3: Explicit vowel keyword
    if any(kw in lower for kw in VOWEL_KEYWORDS):
        logger.info(f"Router: vowel keyword in '{text[:60]}' -> intent=vowel")
        return "vowel"

    # Rule 4: Embedded sqrt phrase (e.g. "what is sqrt of 144?")
    if _SQRT_PATTERN.search(lower):
        logger.info(f"Router: sqrt pattern match in '{text[:60]}' -> intent=sqrt")
        return "sqrt"

    # Default: treat as text -> vowel agent
    logger.info(f"Router: plain text '{text[:60]}' -> intent=vowel (default)")
    return "vowel"


def route_intent(state: dict) -> Intent:
    """
    LangGraph edge routing function.
    Maps the current state's intent field to the next node name.
    """
    return state.get("intent", "error")
