#!/usr/bin/env python3
"""
GroqAgentFramework — LangChain + LangGraph + Groq multi-agent CLI.

Two specialized agents:
  Agent 1 (Vowel Review): Analyzes text → identifies vowels via vowelfinder tool
  Agent 2 (Square Root):  Accepts a number → computes sqrt via sqrt_tool

Usage:
    python main.py                        # Interactive REPL mode
    python main.py --input "OpenAI"       # Single query
    python main.py --input "49"           # Single query (sqrt)
    python main.py --demo                 # Run acceptance criteria demos
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env from script directory first, then cwd
load_dotenv(Path(__file__).parent / ".env")
load_dotenv()

from config import config
from utils.logger import get_logger

logger = get_logger("main")


# ── Core query runner ─────────────────────────────────────────────────────────

def run_query(user_input: str, app) -> str:
    """Execute a single user query through the full agent graph."""
    initial_state = {
        "user_input": user_input,
        "intent": "",
        "agent_selected": "",
        "tool_input": None,
        "tool_output": None,
        "final_response": "",
        "error": None,
        "messages": [],
    }

    logger.info(f"Invoking graph | input: {repr(user_input[:80])}")
    result = app.invoke(initial_state)

    agent = result.get("agent_selected", "unknown")
    logger.info(f"Graph complete | agent_selected={agent}")
    return result.get("final_response", "(no response generated)")


# ── Demo mode ─────────────────────────────────────────────────────────────────

def run_demo(app) -> None:
    """
    Run the acceptance criteria from the requirements doc.
    No user input required — useful for validating the full pipeline.
    """
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        console = Console()
    except ImportError:
        console = None

    demo_cases = [
        ("OpenAI is amazing",              "AC-1: text → Vowel Agent"),
        ("49",                             "AC-2: number → Sqrt Agent → 7"),
        ("-16",                            "AC-3: negative → Sqrt error"),
        ("",                               "AC-4: empty → Error handler"),
        ("what is the square root of 144?","AC-5: natural language sqrt"),
        ("rhythm gym",                     "AC-6: text with no vowels"),
        ("   ",                            "AC-7: whitespace → Error handler"),
        ("AaEeIiOoUu",                     "AC-8: all vowels, mixed case"),
    ]

    if console:
        console.print(Panel(
            "[bold cyan]GroqAgentFramework — Acceptance Criteria Demo[/bold cyan]\n"
            "[dim]Running all test cases...[/dim]",
            border_style="cyan",
        ))

    for user_input, label in demo_cases:
        print(f"\n{'─' * 60}")
        print(f"  {label}")
        print(f"  Input:    {repr(user_input)}")
        response = run_query(user_input, app)
        print(f"  Response: {response}")

    print(f"\n{'─' * 60}")
    print("Demo complete.")


# ── Interactive REPL ──────────────────────────────────────────────────────────

def interactive_mode(app) -> None:
    """Run as an interactive terminal REPL."""
    try:
        from rich.console import Console
        from rich.panel import Panel
        console = Console()
        console.print(Panel(
            "[bold cyan]GroqAgentFramework[/bold cyan]\n"
            "[dim]LangChain · LangGraph · Groq · Two-agent system[/dim]\n\n"
            "  • Enter [green]text[/green]   → Vowel Review Agent (finds vowels)\n"
            "  • Enter [green]number[/green] → Square Root Agent  (computes √n)\n\n"
            "  Commands: [cyan]demo[/cyan]  [cyan]exit[/cyan]",
            border_style="cyan",
            expand=False,
        ))
    except ImportError:
        print("GroqAgentFramework — Interactive Mode")
        print("Enter text for vowel analysis, or a number for square root.")
        print("Type 'demo' to run examples, 'exit' to quit.\n")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
            print("Goodbye!")
            break

        if user_input.lower() == "demo":
            run_demo(app)
            continue

        response = run_query(user_input, app)
        print(f"\nAgent: {response}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="GroqAgentFramework — LangChain + LangGraph + Groq"
    )
    parser.add_argument("--input", "-i", type=str, help="Single query to process")
    parser.add_argument("--demo", action="store_true", help="Run acceptance criteria demos")
    args = parser.parse_args()

    # Validate required config
    try:
        config.validate()
    except ValueError as exc:
        print(f"\nConfiguration error:\n  {exc}\n")
        sys.exit(1)

    # Build graph (imports happen here to keep startup fast)
    logger.info("Building agent graph...")
    from graph.workflow import build_graph
    app = build_graph()

    if args.demo:
        run_demo(app)
    elif args.input is not None:
        response = run_query(args.input, app)
        print(f"Response: {response}")
    else:
        interactive_mode(app)


if __name__ == "__main__":
    main()
