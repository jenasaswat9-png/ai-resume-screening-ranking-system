"""
Utility Service

General utility functions used across the backend.
"""

import logging
import time
from functools import wraps
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


def timing_decorator(func: Callable) -> Callable:
    """Decorator to measure execution time of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            logger.info(f"{func.__name__} completed in {elapsed:.4f}s")
            return result
        except Exception as e:
            elapsed = time.perf_counter() - start
            logger.error(f"{func.__name__} failed after {elapsed:.4f}s: {e}")
            raise
    return wrapper


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate text to max_length with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length].rsplit(" ", 1)[0] + "..."


def safe_get(d: Dict, key: str, default: Any = None) -> Any:
    """Safely get a value from a dictionary."""
    if d is None:
        return default
    return d.get(key, default)


def format_score(score: float) -> str:
    """Format a score as a percentage string."""
    return f"{score * 100:.1f}%"


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename for safe storage."""
    import re
    # Remove path traversal
    filename = filename.replace("..", "")
    filename = filename.replace("/", "_").replace("\\", "_")
    # Remove control characters
    filename = re.sub(r"[\x00-\x1f\x7f]", "", filename)
    return filename.strip()
