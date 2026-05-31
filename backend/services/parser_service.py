"""
Resume Parser Service

Handles extraction of text from PDF, DOCX, and TXT files.
Provides structured parsing output with metadata.
"""

import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ParseResult:
    """Structured result from parsing a resume file."""
    filename: str
    text: str
    file_type: str
    file_size_bytes: int
    word_count: int
    char_count: int
    email: Optional[str] = None
    phone: Optional[str] = None
    success: bool = True
    error_message: Optional[str] = None


def extract_email(text: str) -> Optional[str]:
    """Extract the first email address found in text."""
    pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    match = re.search(pattern, text)
    return match.group(0) if match else None


def extract_phone(text: str) -> Optional[str]:
    """Extract the first phone number found in text."""
    pattern = r"(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}"
    match = re.search(pattern, text)
    return match.group(0) if match else None


def parse_pdf(file_bytes: bytes, filename: str) -> ParseResult:
    """Parse a PDF file and extract text using PyPDF2."""
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        text_parts = []

        for page in reader.pages:
            try:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            except Exception as e:
                logger.warning(f"Failed to extract text from a page in {filename}: {e}")
                continue

        full_text = "\n".join(text_parts).strip()

        if not full_text:
            logger.warning(f"No text extracted from PDF: {filename} (may be image-based)")
            return ParseResult(
                filename=filename,
                text="",
                file_type="pdf",
                file_size_bytes=len(file_bytes),
                word_count=0,
                char_count=0,
                success=False,
                error_message="No text extracted - PDF may be image-based or scanned",
            )

        return ParseResult(
            filename=filename,
            text=full_text,
            file_type="pdf",
            file_size_bytes=len(file_bytes),
            word_count=len(full_text.split()),
            char_count=len(full_text),
            email=extract_email(full_text),
            phone=extract_phone(full_text),
        )

    except Exception as e:
        logger.error(f"Error parsing PDF {filename}: {e}")
        return ParseResult(
            filename=filename,
            text="",
            file_type="pdf",
            file_size_bytes=len(file_bytes),
            word_count=0,
            char_count=0,
            success=False,
            error_message=f"PDF parsing error: {str(e)}",
        )


def parse_docx(file_bytes: bytes, filename: str) -> ParseResult:
    """Parse a DOCX file and extract text."""
    try:
        from docx import Document

        doc = Document(io.BytesIO(file_bytes))
        text_parts = []

        for para in doc.paragraphs:
            text_parts.append(para.text)

        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text_parts.append(cell.text)

        full_text = "\n".join(text_parts).strip()

        if not full_text:
            return ParseResult(
                filename=filename,
                text="",
                file_type="docx",
                file_size_bytes=len(file_bytes),
                word_count=0,
                char_count=0,
                success=False,
                error_message="No text extracted from DOCX",
            )

        return ParseResult(
            filename=filename,
            text=full_text,
            file_type="docx",
            file_size_bytes=len(file_bytes),
            word_count=len(full_text.split()),
            char_count=len(full_text),
            email=extract_email(full_text),
            phone=extract_phone(full_text),
        )

    except Exception as e:
        logger.error(f"Error parsing DOCX {filename}: {e}")
        return ParseResult(
            filename=filename,
            text="",
            file_type="docx",
            file_size_bytes=len(file_bytes),
            word_count=0,
            char_count=0,
            success=False,
            error_message=f"DOCX parsing error: {str(e)}",
        )


def parse_txt(file_bytes: bytes, filename: str) -> ParseResult:
    """Parse a TXT file and extract text."""
    try:
        # Try UTF-8 first, then fallback to latin-1
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")

        text = text.strip()

        if not text:
            return ParseResult(
                filename=filename,
                text="",
                file_type="txt",
                file_size_bytes=len(file_bytes),
                word_count=0,
                char_count=0,
                success=False,
                error_message="Empty TXT file",
            )

        return ParseResult(
            filename=filename,
            text=text,
            file_type="txt",
            file_size_bytes=len(file_bytes),
            word_count=len(text.split()),
            char_count=len(text),
            email=extract_email(text),
            phone=extract_phone(text),
        )

    except Exception as e:
        logger.error(f"Error parsing TXT {filename}: {e}")
        return ParseResult(
            filename=filename,
            text="",
            file_type="txt",
            file_size_bytes=len(file_bytes),
            word_count=0,
            char_count=0,
            success=False,
            error_message=f"TXT parsing error: {str(e)}",
        )


def parse_resume(file_bytes: bytes, filename: str) -> ParseResult:
    """
    Parse a resume file and extract text.

    Args:
        file_bytes: Raw bytes of the file
        filename: Original filename with extension

    Returns:
        ParseResult with extracted text and metadata
    """
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return parse_pdf(file_bytes, filename)
    elif extension == ".docx":
        return parse_docx(file_bytes, filename)
    elif extension == ".txt":
        return parse_txt(file_bytes, filename)
    else:
        logger.error(f"Unsupported file type: {extension} for file {filename}")
        return ParseResult(
            filename=filename,
            text="",
            file_type=extension.lstrip("."),
            file_size_bytes=len(file_bytes),
            word_count=0,
            char_count=0,
            success=False,
            error_message=f"Unsupported file type: {extension}",
        )
