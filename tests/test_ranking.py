"""
Tests for the Ranking Service.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.ranking_service import RankingService, WEIGHT_TFIDF, WEIGHT_SKILL, WEIGHT_CATEGORY, WEIGHT_CONFIDENCE


def test_ranking_weights_sum():
    """Test that ranking weights sum to 1.0."""
    total = WEIGHT_TFIDF + WEIGHT_SKILL + WEIGHT_CATEGORY + WEIGHT_CONFIDENCE
    assert abs(total - 1.0) < 1e-6, f"Weights sum to {total}, expected 1.0"


def test_ranking_service_init():
    """Test RankingService initialization."""
    service = RankingService()
    assert service is not None
    assert service.skill_service is not None


def test_rank_candidates_basic():
    """Test basic candidate ranking."""
    service = RankingService()
    resumes = [
        {"filename": "resume1.txt", "text": "Python developer with machine learning and deep learning experience. SQL, TensorFlow, PyTorch."},
        {"filename": "resume2.txt", "text": "JavaScript frontend developer. React, Vue, HTML, CSS. Web development specialist."},
    ]
    jd = "Looking for a Python Data Scientist with Machine Learning, Deep Learning, SQL, TensorFlow experience."

    results = service.rank_candidates(resumes, jd)

    assert len(results) == 2
    assert results[0]["rank"] == 1
    assert results[1]["rank"] == 2
    assert "final_score" in results[0]
    assert "score_breakdown" in results[0]
    assert "matched_skills" in results[0]


def test_rank_candidates_empty():
    """Test ranking with empty resume list."""
    service = RankingService()
    results = service.rank_candidates([], "some job description")
    assert results == []


def test_score_single():
    """Test single resume scoring."""
    service = RankingService()
    resume_text = "Python developer with machine learning experience. SQL, TensorFlow."
    jd = "Python Data Scientist with Machine Learning, SQL, TensorFlow."

    result = service.score_single(resume_text, jd)

    assert "final_score" in result
    assert "similarity_score" in result
    assert "matched_skills" in result
    assert result["final_score"] >= 0.0
    assert result["final_score"] <= 1.0


def test_python_resume_ranks_higher():
    """Test that a Python resume ranks higher for a Python JD."""
    service = RankingService()
    resumes = [
        {"filename": "python_dev.txt", "text": "Python developer with pandas numpy scikit-learn tensorflow deep learning NLP SQL."},
        {"filename": "web_dev.txt", "text": "JavaScript HTML CSS React frontend web developer. No Python experience."},
    ]
    jd = "Python machine learning engineer with tensorflow pandas numpy experience required."

    results = service.rank_candidates(resumes, jd)

    # Python dev should rank #1
    assert results[0]["filename"] == "python_dev.txt"
    assert results[0]["final_score"] >= results[1]["final_score"]
