"""
Tests for the Model Service.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.model_service import ModelService


def test_model_service_init():
    """Test ModelService initialization."""
    service = ModelService()
    assert service is not None
    # Model may or may not be loaded depending on artifacts


def test_predict_category_empty():
    """Test prediction with empty text."""
    service = ModelService()
    result = service.predict_category("")
    assert result["predicted_category"] == "unknown"
    assert result["confidence"] == 0.0


def test_predict_category_none():
    """Test prediction with None-like text."""
    service = ModelService()
    result = service.predict_category("   ")
    assert result["predicted_category"] == "unknown"


def test_compute_category_alignment_match():
    """Test category alignment when categories match."""
    service = ModelService()
    score = service.compute_category_alignment("Data Science", "Data Science", 0.9, 0.9)
    assert score == 1.0


def test_compute_category_alignment_mismatch():
    """Test category alignment when categories differ."""
    service = ModelService()
    score = service.compute_category_alignment("Web Dev", "Data Science", 0.5, 0.5)
    assert score < 0.5  # Should be low for mismatch


def test_get_model_info():
    """Test model info retrieval."""
    service = ModelService()
    info = service.get_model_info()
    assert isinstance(info, dict)
    assert "loaded" in info
    assert "num_categories" in info


def test_get_artifacts_info():
    """Test artifacts info retrieval."""
    service = ModelService()
    info = service.get_artifacts_info()
    assert isinstance(info, dict)
    assert any(name in info for name in ["baseline_model.pkl", "vectorizer.pkl", "label_encoder.pkl"])
