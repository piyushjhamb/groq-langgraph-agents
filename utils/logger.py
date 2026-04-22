"""
Centralized logging setup.

All modules import get_logger(__name__) from here to ensure consistent
formatting across the entire framework. Log level is controlled via
the LOG_LEVEL environment variable (default: INFO).
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for the given module name."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s  [%(levelname)-8s]  %(name)-25s  ->  %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.propagate = False

    # Defer to config to avoid circular imports at module load time
    try:
        from config import config
        level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)
    except Exception:
        level = logging.INFO

    logger.setLevel(level)
    return logger
