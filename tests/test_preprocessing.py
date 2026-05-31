"""
Tests for the Preprocessing Service.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.preprocessing_service import (
    get_preprocessing_config,
    preprocess_job_description,
    preprocess_resume_text,
    preprocess_text,
    remove_emails,
    remove_punctuation,
    remove_urls,
    remove_extra_whitespace,
)


def test_remove_urls():
    """Test URL removal."""
    text = "Visit https://example.com and http://test.org for more info."
    result = remove_urls(text)
    assert "https://" not in result
    assert "http://" not in result
    assert "example.com" not in result


def test_remove_emails():
    """Test email removal."""
    text = "Contact john@example.com for details."
    result = remove_emails(text)
    assert "john@example.com" not in result


def test_remove_punctuation():
    """Test punctuation removal."""
    text = "Hello, world! How are you?"
    result = remove_punctuation(text)
    assert "," not in result
    assert "!" not in result
    assert "?" not in result


def test_remove_extra_whitespace():
    """Test whitespace normalization."""
    text = "Too    many     spaces\nand newlines"
    result = remove_extra_whitespace(text)
    assert "  " not in result


def test_preprocess_text_basic():
    """Test full preprocessing pipeline."""
    text = "Hello World! Visit https://example.com. Contact me at test@email.com"
    result = preprocess_text(text)
    assert "https://" not in result
    assert "test@email.com" not in result
    assert "hello" in result  # lowercase
    assert "world" in result


def test_preprocess_empty_text():
    """Test preprocessing empty text."""
    result = preprocess_text("")
    assert result == ""


def test_preprocess_none():
    """Test preprocessing None input."""
    result = preprocess_text(None)
    assert result == ""


def test_preprocess_job_description():
    """Test job description preprocessing."""
    jd = "We are looking for a Python developer! Visit https://company.com/jobs"
    result = preprocess_job_description(jd)
    assert "python" in result
    assert "https://" not in result
    assert isinstance(result, str)


def test_preprocess_resume_text():
    """Test resume text preprocessing."""
    resume = "Experienced Data Scientist with Python, Machine Learning skills."
    result = preprocess_resume_text(resume)
    assert "python" in result
    assert "machine" in result
    assert isinstance(result, str)


def test_get_preprocessing_config():
    """Test preprocessing config retrieval."""
    config = get_preprocessing_config()
    assert isinstance(config, dict)
    assert "lowercase" in config
    assert config["lowercase"] is True
