"""
Unit tests for vowelfinder and sqrt_tool.

These tests exercise the tools directly (no LLM or Groq API needed),
so they run fast and offline.

Run with:
    pytest tests/test_tools.py -v
"""

import math
import pytest
from tools.vowel_finder import vowelfinder
from tools.sqrt_tool import sqrt_tool


# ─── vowelfinder tests ────────────────────────────────────────────────────────

class TestVowelFinder:
    """Acceptance criteria + edge cases for the vowelfinder tool."""

    def test_normal_text_openai(self):
        """Acceptance criterion: 'OpenAI is amazing' → detects vowels and counts."""
        # O, e, A, I, i, a, a, i → {o:1, e:1, a:3, i:3} = 8 total
        result = vowelfinder.invoke({"text": "OpenAI is amazing"})
        assert result["total_count"] == 8
        assert set(result["vowels_found"]) == {"o", "e", "a", "i"}
        assert result["counts_per_vowel"]["a"] == 3
        assert result["counts_per_vowel"]["i"] == 3
        assert result["counts_per_vowel"]["o"] == 1
        assert result["counts_per_vowel"]["e"] == 1

    def test_empty_string(self):
        """Edge case: empty input returns zero count."""
        result = vowelfinder.invoke({"text": ""})
        assert result["total_count"] == 0
        assert result["vowels_found"] == []
        assert result["counts_per_vowel"] == {}

    def test_whitespace_only(self):
        """Edge case: whitespace-only input has no vowels."""
        result = vowelfinder.invoke({"text": "   \t\n  "})
        assert result["total_count"] == 0

    def test_non_alphabetic_input(self):
        """Edge case: numbers and symbols contain no vowels."""
        result = vowelfinder.invoke({"text": "12345 !@#$%"})
        assert result["total_count"] == 0
        assert result["vowels_found"] == []

    def test_no_vowels_in_alphabetic(self):
        """Edge case: valid word with no vowels (rhythm, gym)."""
        result = vowelfinder.invoke({"text": "rhythm gym"})
        assert result["total_count"] == 0

    def test_mixed_case_normalized(self):
        """Uppercase and lowercase vowels are counted together under lowercase key."""
        result = vowelfinder.invoke({"text": "AaEeIiOoUu"})
        assert result["total_count"] == 10
        assert set(result["vowels_found"]) == {"a", "e", "i", "o", "u"}
        for vowel in ("a", "e", "i", "o", "u"):
            assert result["counts_per_vowel"][vowel] == 2

    def test_all_five_vowels_present(self):
        """All five vowel types detected correctly."""
        result = vowelfinder.invoke({"text": "aeiou"})
        assert result["total_count"] == 5
        assert set(result["vowels_found"]) == {"a", "e", "i", "o", "u"}

    def test_repeated_single_vowel(self):
        """Count accumulates correctly for repeated vowels."""
        result = vowelfinder.invoke({"text": "aaa"})
        assert result["total_count"] == 3
        assert result["counts_per_vowel"]["a"] == 3

    def test_returns_deterministic_results(self):
        """Same input always produces the same output."""
        r1 = vowelfinder.invoke({"text": "hello"})
        r2 = vowelfinder.invoke({"text": "hello"})
        assert r1 == r2

    def test_message_field_present(self):
        """Result always includes a message field."""
        result = vowelfinder.invoke({"text": "hello"})
        assert "message" in result
        assert isinstance(result["message"], str)


# ─── sqrt_tool tests ──────────────────────────────────────────────────────────

class TestSqrtTool:
    """Acceptance criteria + edge cases for the sqrt_tool."""

    def test_perfect_square_49(self):
        """Acceptance criterion: sqrt(49) = 7."""
        result = sqrt_tool.invoke({"number": 49})
        assert result["status"] == "success"
        assert result["sqrt_result"] == 7.0
        assert result["original_number"] == 49.0

    def test_perfect_square_144(self):
        """Large perfect square."""
        result = sqrt_tool.invoke({"number": 144})
        assert result["status"] == "success"
        assert result["sqrt_result"] == 12.0

    def test_perfect_square_1(self):
        """sqrt(1) = 1."""
        result = sqrt_tool.invoke({"number": 1})
        assert result["status"] == "success"
        assert result["sqrt_result"] == 1.0

    def test_zero(self):
        """Acceptance criterion: sqrt(0) = 0."""
        result = sqrt_tool.invoke({"number": 0})
        assert result["status"] == "success"
        assert result["sqrt_result"] == 0.0

    def test_float_input(self):
        """Floating-point input handled correctly."""
        result = sqrt_tool.invoke({"number": 2.25})
        assert result["status"] == "success"
        assert result["sqrt_result"] == pytest.approx(1.5, rel=1e-5)

    def test_large_number(self):
        """Large number computed correctly."""
        result = sqrt_tool.invoke({"number": 1_000_000})
        assert result["status"] == "success"
        assert result["sqrt_result"] == pytest.approx(1000.0, rel=1e-5)

    def test_irrational_result(self):
        """Non-perfect square returns a rounded float."""
        result = sqrt_tool.invoke({"number": 2})
        assert result["status"] == "success"
        assert result["sqrt_result"] == pytest.approx(math.sqrt(2), rel=1e-5)

    def test_negative_number(self):
        """Acceptance criterion: negative number returns structured error."""
        result = sqrt_tool.invoke({"number": -16})
        assert result["status"] == "error"
        assert result["sqrt_result"] is None
        assert "negative" in result["message"].lower()

    def test_negative_float(self):
        """Negative float also returns error."""
        result = sqrt_tool.invoke({"number": -0.5})
        assert result["status"] == "error"

    def test_message_field_success(self):
        """Successful result includes a message with the answer."""
        result = sqrt_tool.invoke({"number": 25})
        assert result["status"] == "success"
        assert "5.0" in result["message"] or "25" in result["message"]

    def test_message_field_error(self):
        """Error result includes an informative message."""
        result = sqrt_tool.invoke({"number": -1})
        assert "message" in result
        assert len(result["message"]) > 10
