"""
VowelFinder tool — pure Python, deterministic vowel analysis.

Wrapped with LangChain's @tool decorator so it integrates seamlessly
with the LangChain tool-binding and function-calling infrastructure.

Design notes:
- Counts both lowercase and uppercase vowels, but normalizes counts to lowercase keys.
- Returns a structured dict so the LLM can format a rich response.
- Deterministic: same input always produces the same output.
"""

from langchain_core.tools import tool

# All vowel characters (case-sensitive for detection)
_VOWELS = frozenset("aeiouAEIOU")


@tool
def vowelfinder(text: str) -> dict:
    """
    Analyze text to find all vowels, their individual counts, and total count.

    Args:
        text: The input string to analyze.

    Returns:
        A dict containing:
          - input_text: the original input
          - vowels_found: sorted list of unique vowels (lowercase) found
          - counts_per_vowel: dict mapping each vowel to its occurrence count
          - total_count: total number of vowel characters
          - message: a human-readable summary
    """
    if not text:
        return {
            "input_text": text,
            "vowels_found": [],
            "counts_per_vowel": {},
            "total_count": 0,
            "message": "Input is empty — no vowels to find.",
        }

    counts: dict[str, int] = {}
    for char in text:
        if char in _VOWELS:
            key = char.lower()
            counts[key] = counts.get(key, 0) + 1

    total = sum(counts.values())

    if total == 0:
        message = "No vowels found in the provided text."
    else:
        summary = ", ".join(f"{v}({n})" for v, n in sorted(counts.items()))
        message = f"Found {total} vowel(s): {summary}."

    return {
        "input_text": text,
        "vowels_found": sorted(counts.keys()),
        "counts_per_vowel": counts,
        "total_count": total,
        "message": message,
    }
