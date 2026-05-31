"""
Text Preprocessing Service

Provides NLP preprocessing pipeline for resumes and job descriptions.
Includes cleaning, normalization, tokenization, stopword removal, and lemmatization.
"""

import logging
import re
import string
from typing import List, Optional

import nltk

logger = logging.getLogger(__name__)

# Ensure NLTK data is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)

try:
    nltk.data.find("taggers/averaged_perceptron_tagger")
except LookupError:
    nltk.download("averaged_perceptron_tagger", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Initialize shared resources
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))

# Custom stopwords to preserve (technical terms that appear in stopwords list)
_preserve = {
    "it", "its", "own", "too", "very", "so", "just", "don", "does",
}
STOPWORDS = _stop_words - _preserve

# Regex patterns
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
EXTRA_WHITESPACE = re.compile(r"\s+")
NON_ASCII = re.compile(r"[^\x00-\x7F]+")


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return URL_PATTERN.sub(" ", text)


def remove_emails(text: str) -> str:
    """Remove email addresses from text."""
    return EMAIL_PATTERN.sub(" ", text)


def remove_phone_numbers(text: str) -> str:
    """Remove phone numbers from text."""
    return PHONE_PATTERN.sub(" ", text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation characters from text."""
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_extra_whitespace(text: str) -> str:
    """Collapse multiple whitespace characters into single space."""
    return EXTRA_WHITESPACE.sub(" ", text).strip()


def remove_non_ascii(text: str) -> str:
    """Remove non-ASCII characters."""
    return NON_ASCII.sub(" ", text)


def remove_numbers(text: str) -> str:
    """Remove standalone numbers (preserve years like 2020)."""
    return re.sub(r"\b\d+(?!\w)", " ", text)


def to_lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def tokenize(text: str) -> List[str]:
    """Tokenize text into words."""
    try:
        return word_tokenize(text)
    except Exception as e:
        logger.warning(f"NLTK tokenization failed: {e}. Falling back to simple split.")
        return text.split()


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove stopwords from token list."""
    return [token for token in tokens if token not in STOPWORDS]


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Lemmatize a list of tokens."""
    return [_lemmatizer.lemmatize(token) for token in tokens]


def lemmatize_text(text: str) -> str:
    """Lemmatize text (tokenize -> lemmatize -> detokenize)."""
    tokens = tokenize(text)
    lemmas = lemmatize_tokens(tokens)
    return " ".join(lemmas)


def preprocess_text(
    text: str,
    remove_urls_flag: bool = True,
    remove_emails_flag: bool = True,
    remove_phones_flag: bool = True,
    lowercase: bool = True,
    remove_punct: bool = True,
    remove_nums: bool = False,
    remove_stop: bool = True,
    lemmatize: bool = True,
    min_token_length: int = 2,
) -> str:
    """
    Full preprocessing pipeline for a text document.

    Args:
        text: Raw input text
        remove_urls_flag: Whether to remove URLs
        remove_emails_flag: Whether to remove emails
        remove_phones_flag: Whether to remove phone numbers
        lowercase: Whether to convert to lowercase
        remove_punct: Whether to remove punctuation
        remove_nums: Whether to remove standalone numbers
        remove_stop: Whether to remove stopwords
        lemmatize: Whether to lemmatize tokens
        min_token_length: Minimum token length to keep

    Returns:
        Cleaned and normalized text string
    """
    if not text or not isinstance(text, str):
        return ""

    # Remove URLs, emails, phone numbers
    if remove_urls_flag:
        text = remove_urls(text)
    if remove_emails_flag:
        text = remove_emails(text)
    if remove_phones_flag:
        text = remove_phone_numbers(text)

    # Lowercase
    if lowercase:
        text = to_lowercase(text)

    # Remove punctuation
    if remove_punct:
        text = remove_punctuation(text)

    # Remove numbers (optional)
    if remove_nums:
        text = remove_numbers(text)

    # Normalize whitespace
    text = remove_extra_whitespace(text)

    # Tokenize
    tokens = tokenize(text)

    # Remove stopwords
    if remove_stop:
        tokens = remove_stopwords(tokens)

    # Filter by minimum length
    tokens = [t for t in tokens if len(t) >= min_token_length]

    # Lemmatize
    if lemmatize:
        tokens = lemmatize_tokens(tokens)

    return " ".join(tokens)


def preprocess_job_description(text: str) -> str:
    """
    Preprocess a job description text using standard settings.

    Args:
        text: Raw job description text

    Returns:
        Cleaned job description text
    """
    return preprocess_text(
        text,
        remove_urls_flag=True,
        remove_emails_flag=True,
        remove_phones_flag=True,
        lowercase=True,
        remove_punct=True,
        remove_nums=False,
        remove_stop=True,
        lemmatize=True,
        min_token_length=2,
    )


def preprocess_resume_text(text: str) -> str:
    """
    Preprocess a resume text using standard settings.
    Same pipeline as job description for consistency.

    Args:
        text: Raw resume text

    Returns:
        Cleaned resume text
    """
    return preprocess_text(
        text,
        remove_urls_flag=True,
        remove_emails_flag=True,
        remove_phones_flag=True,
        lowercase=True,
        remove_punct=True,
        remove_nums=False,
        remove_stop=True,
        lemmatize=True,
        min_token_length=2,
    )


def get_preprocessing_config() -> dict:
    """Return the current preprocessing configuration for reproducibility."""
    return {
        "remove_urls": True,
        "remove_emails": True,
        "remove_phones": True,
        "lowercase": True,
        "remove_punctuation": True,
        "remove_numbers": False,
        "remove_stopwords": True,
        "lemmatize": True,
        "min_token_length": 2,
        "stopwords_count": len(STOPWORDS),
        "preserved_stopwords": list(_preserve),
    }
