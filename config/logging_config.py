"""
=============================================================================
Logging Configuration
=============================================================================
Sets up a unified logger for the entire Predictive Maintenance system.
Logs are written to both the console (colored) and a rotating log file.
=============================================================================
"""

import logging
import logging.handlers
import sys
from pathlib import Path

from config.settings import LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT, LOG_FILE  # type: ignore[import-not-found]


def setup_logging(name: str = "PdM") -> logging.Logger:
    """
    Configure and return a logger with console and file handlers.

    Args:
        name: Name for the logger (appears in log messages).

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    # ── Formatter ──────────────────────────────────────────────
    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # ── Console Handler ───────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ── File Handler (Rotating) ────────────────────────────────
    try:
        log_dir = Path(LOG_FILE).parent
        log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = logging.handlers.RotatingFileHandler(
            filename=str(LOG_FILE),
            maxBytes=5 * 1024 * 1024,   # 5 MB per file
            backupCount=3,              # Keep 3 backup files
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except (OSError, PermissionError) as e:
        logger.warning(f"Could not create log file handler: {e}")
        logger.warning("Continuing with console-only logging.")

    return logger


# ── Global logger instance ────────────────────────────────────
# Import this in any module:  from config.logging_config import logger
logger = setup_logging("PdM")
