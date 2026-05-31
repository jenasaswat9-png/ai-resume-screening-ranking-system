"""
Tests for the Resume Parser Service.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.parser_service import (
    ParseResult,
    extract_email,
    extract_phone,
    parse_resume,
    parse_txt,
)


def test_extract_email():
    """Test email extraction from text."""
    text = "Contact me at john.doe@example.com for details."
    assert extract_email(text) == "john.doe@example.com"


def test_extract_email_not_found():
    """Test email extraction when no email exists."""
    text = "This text has no email address."
    assert extract_email(text) is None


def test_extract_phone():
    """Test phone extraction from text."""
    text = "Call me at (555) 123-4567 or 555-987-6543"
    phone = extract_phone(text)
    assert phone is not None


def test_extract_phone_not_found():
    """Test phone extraction when no phone exists."""
    text = "No phone number here."
    assert extract_phone(text) is None


def test_parse_txt():
    """Test parsing a TXT file."""
    content = b"This is a test resume.\nSkills: Python, Machine Learning.\nEmail: test@example.com"
    result = parse_txt(content, "test_resume.txt")
    assert result.success is True
    assert result.file_type == "txt"
    assert "Python" in result.text
    assert result.email == "test@example.com"
    assert result.word_count > 0


def test_parse_empty_txt():
    """Test parsing an empty TXT file."""
    result = parse_txt(b"", "empty.txt")
    assert result.success is False


def test_parse_unsupported_format():
    """Test parsing an unsupported file format."""
    result = parse_resume(b"some data", "file.xyz")
    assert result.success is False
    assert "Unsupported" in result.error_message


def test_parse_result_dataclass():
    """Test ParseResult dataclass."""
    result = ParseResult(
        filename="test.pdf",
        text="Sample text",
        file_type="pdf",
        file_size_bytes=1024,
        word_count=10,
        char_count=50,
    )
    assert result.filename == "test.pdf"
    assert result.success is True
