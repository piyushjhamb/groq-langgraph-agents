"""
Unit tests for the router — no LLM or API needed.

Tests verify that detect_intent() correctly classifies inputs
into vowel, sqrt, or error intents based on rules alone.

Run with:
    pytest tests/test_routing.py -v
"""

import pytest
from graph.router import detect_intent


class TestRouter:
    """Rule-based routing classification tests."""

    # ── Numeric inputs → sqrt ────────────────────────────────────────────────

    def test_pure_integer(self):
        assert detect_intent("49") == "sqrt"

    def test_pure_float(self):
        assert detect_intent("2.25") == "sqrt"

    def test_negative_number(self):
        assert detect_intent("-16") == "sqrt"

    def test_zero(self):
        assert detect_intent("0") == "sqrt"

    def test_large_number(self):
        assert detect_intent("1000000") == "sqrt"

    def test_number_with_surrounding_whitespace(self):
        assert detect_intent("  49  ") == "sqrt"

    def test_decimal_starting_with_dot(self):
        # ".5" is a valid float
        assert detect_intent(".5") == "sqrt"

    # ── sqrt keywords → sqrt ─────────────────────────────────────────────────

    def test_sqrt_keyword(self):
        assert detect_intent("sqrt 25") == "sqrt"

    def test_square_root_phrase(self):
        assert detect_intent("what is the square root of 144?") == "sqrt"

    def test_square_root_keyword(self):
        assert detect_intent("square root of 9") == "sqrt"

    def test_root_of_phrase(self):
        assert detect_intent("root of 64") == "sqrt"

    # ── Vowel keywords → vowel ───────────────────────────────────────────────

    def test_vowel_keyword_explicit(self):
        assert detect_intent("find vowels in this text") == "vowel"

    def test_count_vowels_phrase(self):
        assert detect_intent("count vowels in Python") == "vowel"

    # ── Plain text → vowel (default) ─────────────────────────────────────────

    def test_plain_text(self):
        assert detect_intent("OpenAI is amazing") == "vowel"

    def test_single_word(self):
        assert detect_intent("hello") == "vowel"

    def test_sentence_with_numbers_in_text(self):
        # "I have 3 cats" is text, not a sqrt query
        assert detect_intent("I have 3 cats") == "vowel"

    def test_alphanumeric_text(self):
        # Not a pure number → defaults to vowel
        assert detect_intent("hello123") == "vowel"

    # ── Error cases ───────────────────────────────────────────────────────────

    def test_empty_string(self):
        assert detect_intent("") == "error"

    def test_whitespace_only(self):
        assert detect_intent("   ") == "error"

    def test_tab_only(self):
        assert detect_intent("\t\n") == "error"

    def test_none_is_error(self):
        # None input should return error
        assert detect_intent(None) == "error"


class TestRouteIntent:
    """Tests for the LangGraph edge function."""

    def test_routes_vowel_intent(self):
        from graph.router import route_intent
        assert route_intent({"intent": "vowel"}) == "vowel"

    def test_routes_sqrt_intent(self):
        from graph.router import route_intent
        assert route_intent({"intent": "sqrt"}) == "sqrt"

    def test_routes_error_intent(self):
        from graph.router import route_intent
        assert route_intent({"intent": "error"}) == "error"

    def test_routes_missing_intent_to_error(self):
        from graph.router import route_intent
        assert route_intent({}) == "error"
