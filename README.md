# GroqAgentFramework

A modular multi-agent AI framework built with **LangChain**, **LangGraph**, and **Groq** as the LLM inference provider.

Two specialized agents work together inside a LangGraph state machine:

| Agent | Responsibility | Tool |
|---|---|---|
| **Vowel Review Agent** | Analyzes text and identifies vowels | `vowelfinder` |
| **Square Root Agent** | Computes the square root of a number | `sqrt_tool` |

---

## Architecture

```
User Input
    │
    ▼
input_processor          ← rule-based intent classifier (no LLM cost)
    │
    ├── intent = "vowel" ──→ VowelAgent ──→ vowelfinder tool ──→ response_formatter
    ├── intent = "sqrt"  ──→ SqrtAgent  ──→ sqrt_tool        ──→ response_formatter
    └── intent = "error" ──→ error_handler
                                                                      │
                                                                      ▼
                                                                  Final Output
```

Each agent node runs a **ReAct-style loop**: LLM call → tool execution → LLM formats the result. The tools are pure Python and deterministic — the LLM decides *when* to call them, never *how* to compute the answer.

### Graph State

Every node reads from and writes to a shared `AgentState`:

```python
AgentState:
  user_input      # raw input from the user
  intent          # "vowel" | "sqrt" | "error" | "unknown"
  agent_selected  # which agent handled the request
  tool_input      # what was passed into the tool
  tool_output     # structured dict returned by the tool
  final_response  # human-readable answer
  error           # error message (or None)
  messages        # LangChain message history (auto-merged)
```

---

## Project Structure

```
groq-langgraph-agents/
├── .env                        ← API keys and config (git-ignored)
├── requirements.txt
├── pytest.ini
├── config.py                   ← Centralized config from env vars
├── state.py                    ← LangGraph AgentState TypedDict
├── main.py                     ← CLI entry point (interactive + demo)
│
├── tools/
│   ├── vowel_finder.py         ← @tool: vowelfinder(text) → vowel analysis
│   └── sqrt_tool.py            ← @tool: sqrt_tool(number) → square root
│
├── prompts/
│   ├── vowel_prompt.py         ← System prompt for Vowel Agent
│   └── sqrt_prompt.py          ← System prompt for Sqrt Agent
│
├── agents/
│   ├── base.py                 ← Shared LLM + tool-calling loop
│   ├── vowel_agent.py          ← LangGraph node: Vowel Review Agent
│   └── sqrt_agent.py           ← LangGraph node: Square Root Agent
│
├── graph/
│   ├── router.py               ← Hybrid rule-based intent detector
│   ├── nodes.py                ← input_processor, formatter, error_handler
│   └── workflow.py             ← LangGraph StateGraph definition
│
├── utils/
│   ├── logger.py               ← Centralized logging
│   └── validators.py           ← Input validation and sanitization
│
└── tests/
    ├── test_tools.py           ← Unit tests for vowelfinder + sqrt_tool
    └── test_routing.py         ← Unit tests for router logic
```

---

## Quickstart

### 1. Prerequisites

- Python 3.10+
- A free Groq API key — get one at [console.groq.com](https://console.groq.com)

### 2. Install dependencies

```bash
cd groq-langgraph-agents
pip install -r requirements.txt
```

### 3. Configure your API key

Open `.env` and add your key:

```env
GROQ_API_KEY=gsk_your_key_here
```

### 4. Run

```bash
# Interactive REPL
python main.py

# Single query
python main.py --input "OpenAI is amazing"
python main.py --input "49"

# Run all acceptance criteria demos
python main.py --demo
```

---

## Usage Examples

### Vowel Review Agent

```
You: OpenAI is amazing
Agent: In "OpenAI is amazing" I found 8 vowels: a×3, e×1, i×3, o×1.
```

```
You: rhythm gym
Agent: No vowels found in "rhythm gym" — this text contains only consonants.
```

```
You: AaEeIiOoUu
Agent: In "AaEeIiOoUu" I found 10 vowels: a×2, e×2, i×2, o×2, u×2.
```

### Square Root Agent

```
You: 49
Agent: The square root of 49 is 7.0.
```

```
You: what is the square root of 144?
Agent: The square root of 144 is 12.0.
```

```
You: -16
Agent: Cannot compute √-16: square roots of negative numbers are complex numbers.
       Please provide a non-negative number.
```

```
You: 0
Agent: The square root of 0 is 0.0.
```

### Built-in commands (interactive mode)

| Command | Action |
|---|---|
| `demo` | Run all acceptance criteria examples |
| `exit` / `quit` | Exit the program |

---

## Routing Logic

The router classifies intent **without an LLM call** (fast and free):

| Input pattern | Detected intent | Agent |
|---|---|---|
| Pure number (`49`, `-2.5`, `0`) | `sqrt` | Square Root Agent |
| Contains `sqrt`, `square root`, `root of`, `√` | `sqrt` | Square Root Agent |
| Contains `vowel`, `count vowel`, `find vowel` | `vowel` | Vowel Review Agent |
| Phrase like `"square root of 144"` | `sqrt` | Square Root Agent |
| Any other text (default) | `vowel` | Vowel Review Agent |
| Empty or whitespace-only | `error` | Error Handler |

---

## Tools

### `vowelfinder(text: str) → dict`

Deterministic vowel analysis. Returns:

```python
{
    "input_text":       "OpenAI is amazing",
    "vowels_found":     ["a", "e", "i", "o"],
    "counts_per_vowel": {"a": 3, "e": 1, "i": 3, "o": 1},
    "total_count":      8,
    "message":          "Found 8 vowel(s): a(3), e(1), i(3), o(1)."
}
```

Handles: empty strings, whitespace-only, non-alphabetic, mixed-case.

### `sqrt_tool(number: float) → dict`

Computes square root with configurable precision. Returns:

```python
# Success
{
    "original_number": 49.0,
    "sqrt_result":     7.0,
    "status":          "success",
    "message":         "√49.0 = 7.0"
}

# Error (negative input)
{
    "original_number": -16.0,
    "sqrt_result":     None,
    "status":          "error",
    "message":         "Cannot compute the square root of a negative number..."
}
```

Handles: integers, floats, zero, negatives, NaN, non-numeric input.

---

## Configuration

All settings are controlled via `.env` (or environment variables):

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Model to use |
| `TEMPERATURE` | `0.0` | LLM temperature (0 = deterministic) |
| `MAX_TOKENS` | `1024` | Max tokens per LLM response |
| `TIMEOUT_SECONDS` | `30` | LLM call timeout |
| `MAX_RETRIES` | `2` | Retries on transient failures |
| `SQRT_PRECISION` | `6` | Decimal places for sqrt results |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`) |

### Supported Models (tool-calling required)

- `llama-3.3-70b-versatile` *(recommended)*
- `llama-3.1-70b-versatile`
- `mixtral-8x7b-32768`

---

## Running Tests

The unit tests cover all tools and routing logic — **no API key required**.

```bash
# Run all tests
pytest tests/ -v

# Run only tool tests
pytest tests/test_tools.py -v

# Run only routing tests
pytest tests/test_routing.py -v
```

### Test coverage

| Test file | What it tests |
|---|---|
| `test_tools.py` | `vowelfinder` (10 cases) + `sqrt_tool` (11 cases) |
| `test_routing.py` | `detect_intent()` (19 cases) + `route_intent()` (4 cases) |

---

## Extending the Framework

### Adding a new agent

1. Create `tools/my_tool.py` with a `@tool` function
2. Create `prompts/my_prompt.py` with a system prompt
3. Create `agents/my_agent.py` with a LangGraph node function
4. Add the node to `graph/workflow.py`
5. Add a routing rule to `graph/router.py`

The framework is designed so each layer (tools, prompts, agents, routing) is independently modifiable.

### Enabling LangSmith tracing

Uncomment and fill in `.env`:

```env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=groq-agent-framework
```

---

## Tech Stack

| Component | Library |
|---|---|
| LLM inference | [Groq](https://groq.com) + `langchain-groq` |
| Agent orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| Tool binding & prompts | [LangChain](https://python.langchain.com/) |
| Terminal UI | [Rich](https://rich.readthedocs.io/) |
| Testing | [pytest](https://pytest.org/) |

---
