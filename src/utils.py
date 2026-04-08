"""
=============================================================================
Utility Functions
=============================================================================
Shared helper functions used across the PDM system.
=============================================================================
"""

import sys
import time
from pathlib import Path
from typing import Any
from functools import wraps

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.logging_config import logger  # type: ignore[import-not-found]


def timer(func):
    """Decorator to time function execution."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"  ⏱  {func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def format_number(n: float, decimals: int = 2) -> str:
    """Format a number with commas and decimal places."""
    if isinstance(n, int) or n == int(n):
        return f"{int(n):,}"
    return f"{n:,.{decimals}f}"


def print_section_header(title: str, char: str = "=", width: int = 70):
    """Print a formatted section header."""
    logger.info(f"\n{char * width}")
    logger.info(f"  {title}")
    logger.info(f"{char * width}")


def df_summary(df: pd.DataFrame, name: str = "DataFrame") -> str:
    """Generate a concise summary string for a DataFrame."""
    return (
        f"{name}: {df.shape[0]:,} rows × {df.shape[1]} cols | "
        f"Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB"
    )


def ensure_directory(path: Path) -> Path:
    """Create directory if it doesn't exist, return the path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
