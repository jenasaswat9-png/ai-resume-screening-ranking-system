"""
Helper Utilities

Shared helper functions for the backend.
"""

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def ensure_dir(path: str) -> str:
    """Ensure a directory exists, creating it if necessary."""
    os.makedirs(path, exist_ok=True)
    return path


def get_artifacts_dir() -> str:
    """Get the artifacts directory path."""
    return str(get_project_root() / "artifacts")


def get_data_dir() -> str:
    """Get the data directory path."""
    return str(get_project_root() / "data")


def file_exists(path: str) -> bool:
    """Check if a file exists."""
    return os.path.exists(path) and os.path.isfile(path)
