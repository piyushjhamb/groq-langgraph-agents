"""
Centralized configuration loaded from environment variables.

All sensitive values (API keys) are read from .env or the environment —
never hardcoded. Call config.validate() at startup to catch missing keys early.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Groq LLM settings
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.0"))
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "1024"))
    TIMEOUT: int = int(os.getenv("TIMEOUT_SECONDS", "30"))
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "2"))

    # Tool settings
    SQRT_PRECISION: int = int(os.getenv("SQRT_PRECISION", "6"))

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_SENSITIVE_DATA: bool = os.getenv("LOG_SENSITIVE_DATA", "false").lower() == "true"

    @classmethod
    def validate(cls) -> None:
        """Raise ValueError if required config is missing."""
        if not cls.GROQ_API_KEY.strip():
            raise ValueError(
                "GROQ_API_KEY is not set.\n"
                "  1. Get a free key at: https://console.groq.com\n"
                "  2. Add it to .env: GROQ_API_KEY=gsk_your_key_here"
            )


config = Config()
