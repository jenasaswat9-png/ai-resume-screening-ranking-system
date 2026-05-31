"""
Tests for the FastAPI endpoints.

Uses httpx TestClient for async endpoint testing.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_endpoint():
    """Test the health check endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_root_endpoint():
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "version" in data


def test_skills_endpoint():
    """Test the skills endpoint."""
    response = client.get("/api/v1/skills")
    assert response.status_code == 200
    data = response.json()
    assert "total_skills" in data
    assert "categories" in data
    assert "skills_by_category" in data
    assert data["total_skills"] > 0


def test_model_info_endpoint():
    """Test the model info endpoint."""
    response = client.get("/api/v1/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "loaded" in data
    assert "num_categories" in data


def test_artifacts_info_endpoint():
    """Test the artifacts info endpoint."""
    response = client.get("/api/v1/artifacts-info")
    assert response.status_code == 200
    data = response.json()
    assert "artifacts" in data


def test_score_single_endpoint():
    """Test the single score endpoint."""
    payload = {
        "resume_text": "Python developer with machine learning, deep learning, SQL, TensorFlow, scikit-learn experience. Data science background.",
        "job_description": "Looking for a Python Data Scientist with expertise in Machine Learning, Deep Learning, SQL, TensorFlow, and scikit-learn.",
    }
    response = client.post("/api/v1/score-single", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "final_score" in data
    assert "matched_skills" in data
    assert "score_breakdown" in data


def test_score_single_short_resume():
    """Test single score with too-short resume (should fail validation)."""
    payload = {
        "resume_text": "Short text.",
        "job_description": "Job description here.",
    }
    response = client.post("/api/v1/score-single", json=payload)
    assert response.status_code == 422  # Validation error


def test_rank_candidates_endpoint():
    """Test the rank candidates endpoint."""
    payload = {
        "resumes": [
            {"filename": "resume1.txt", "text": "Python machine learning TensorFlow SQL data science."},
            {"filename": "resume2.txt", "text": "JavaScript React HTML CSS frontend web development."},
        ],
        "job_description": "Python data scientist with machine learning and TensorFlow experience.",
    }
    response = client.post("/api/v1/rank-candidates", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) == 2
    assert "ranking_formula" in data
    assert data["results"][0]["rank"] == 1


def test_rank_candidates_empty():
    """Test rank candidates with empty resumes."""
    payload = {
        "resumes": [],
        "job_description": "Some job description.",
    }
    response = client.post("/api/v1/rank-candidates", json=payload)
    assert response.status_code == 400
