"""
Ranking Service

Implements the candidate ranking engine that combines:
- TF-IDF cosine similarity
- Skill match score
- Category alignment (from trained classifier)
- Classifier confidence

Final Score = 0.55 * TF-IDF Cosine Similarity
            + 0.20 * Skill Match Score
            + 0.15 * Category Alignment
            + 0.10 * Classifier Confidence
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.services.model_service import get_model_service
from backend.services.preprocessing_service import (
    preprocess_job_description,
    preprocess_resume_text,
)
from backend.services.skill_service import get_skill_service

logger = logging.getLogger(__name__)

# Ranking weights (must sum to 1.0)
WEIGHT_TFIDF = 0.55
WEIGHT_SKILL = 0.20
WEIGHT_CATEGORY = 0.15
WEIGHT_CONFIDENCE = 0.10


def validate_weights() -> None:
    """Validate that weights sum to 1.0."""
    total = WEIGHT_TFIDF + WEIGHT_SKILL + WEIGHT_CATEGORY + WEIGHT_CONFIDENCE
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Ranking weights must sum to 1.0, got {total}")


validate_weights()


class RankingResult:
    """Result of ranking a single candidate."""

    def __init__(
        self,
        candidate_id: int,
        filename: str,
        raw_text: str,
        preprocessed_text: str,
        tfidf_score: float,
        skill_result: Dict,
        category_result: Dict,
        jd_category: str,
        jd_confidence: float,
        final_score: float,
        rank: int,
    ):
        self.candidate_id = candidate_id
        self.filename = filename
        self.raw_text = raw_text
        self.preprocessed_text = preprocessed_text
        self.tfidf_score = tfidf_score
        self.skill_result = skill_result
        self.category_result = category_result
        self.jd_category = jd_category
        self.jd_confidence = jd_confidence
        self.final_score = final_score
        self.rank = rank

    def to_dict(self) -> Dict:
        """Convert result to dictionary for JSON serialization."""
        # Extract first 200 chars as summary
        summary = self.raw_text[:300].replace("\n", " ").strip() if self.raw_text else ""

        # Build explanation
        reasons = []
        if self.tfidf_score >= 0.7:
            reasons.append(f"Strong content similarity ({self.tfidf_score:.2%})")
        elif self.tfidf_score >= 0.4:
            reasons.append(f"Moderate content similarity ({self.tfidf_score:.2%})")
        else:
            reasons.append(f"Low content similarity ({self.tfidf_score:.2%})")

        if self.skill_result["match_score"] >= 0.7:
            reasons.append(f"Excellent skill match ({self.skill_result['num_matched']}/{self.skill_result['num_required']} skills)")
        elif self.skill_result["match_score"] >= 0.4:
            reasons.append(f"Good skill match ({self.skill_result['num_matched']}/{self.skill_result['num_required']} skills)")
        else:
            reasons.append(f"Weak skill match ({self.skill_result['num_matched']}/{self.skill_result['num_required']} skills)")

        resume_cat = self.category_result.get("predicted_category", "unknown")
        if resume_cat == self.jd_category:
            reasons.append(f"Category alignment: {resume_cat}")
        else:
            reasons.append(f"Category mismatch: resume={resume_cat}, jd={self.jd_category}")

        return {
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "filename": self.filename,
            "final_score": round(self.final_score, 4),
            "score_breakdown": {
                "tfidf_similarity": round(self.tfidf_score, 4),
                "skill_match_score": round(self.skill_result["match_score"], 4),
                "category_alignment": round(
                    1.0 if self.category_result.get("predicted_category") == self.jd_category
                    else 0.3 * (1 - (self.category_result.get("confidence", 0) + self.jd_confidence) / 2),
                    4,
                ),
                "classifier_confidence": round(self.category_result.get("confidence", 0), 4),
                "weighted_tfidf": round(self.tfidf_score * WEIGHT_TFIDF, 4),
                "weighted_skill": round(self.skill_result["match_score"] * WEIGHT_SKILL, 4),
                "weighted_category": round(
                    (1.0 if self.category_result.get("predicted_category") == self.jd_category
                     else 0.3 * (1 - (self.category_result.get("confidence", 0) + self.jd_confidence) / 2))
                    * WEIGHT_CATEGORY, 4,
                ),
                "weighted_confidence": round(self.category_result.get("confidence", 0) * WEIGHT_CONFIDENCE, 4),
            },
            "similarity_score": round(self.tfidf_score, 4),
            "matched_skills": self.skill_result["matched_skills"],
            "missing_skills": self.skill_result["missing_skills"],
            "extra_skills": self.skill_result["extra_skills"],
            "predicted_category": resume_cat,
            "category_confidence": round(self.category_result.get("confidence", 0), 4),
            "jd_category": self.jd_category,
            "summary": summary,
            "explanation": " ".join(reasons),
        }


class RankingService:
    """Service for ranking candidates against a job description."""

    def __init__(self):
        """Initialize the RankingService."""
        self.skill_service = get_skill_service()
        self.model_service = get_model_service()
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            stop_words="english",
        )

    def rank_candidates(
        self,
        resumes: List[Dict],
        job_description: str,
    ) -> List[Dict]:
        """
        Rank multiple candidates against a job description.

        Args:
            resumes: List of dicts with 'filename' and 'text' keys
            job_description: Raw job description text

        Returns:
            List of ranking result dictionaries, sorted by rank
        """
        if not resumes:
            return []

        if not job_description or not job_description.strip():
            raise ValueError("Job description cannot be empty")

        # Preprocess job description
        jd_clean = preprocess_job_description(job_description)

        # Predict JD category
        jd_category_result = self.model_service.predict_category(jd_clean)
        jd_category = jd_category_result.get("predicted_category", "unknown")
        jd_confidence = jd_category_result.get("confidence", 0.0)

        logger.info(f"JD predicted category: {jd_category} (confidence: {jd_confidence:.4f})")

        # Preprocess all resumes
        preprocessed_resumes = []
        for r in resumes:
            clean_text = preprocess_resume_text(r.get("text", ""))
            preprocessed_resumes.append({
                "filename": r["filename"],
                "raw_text": r["text"],
                "clean_text": clean_text,
            })

        # Build TF-IDF vectors
        corpus = [jd_clean] + [r["clean_text"] for r in preprocessed_resumes]

        try:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)
            jd_vector = tfidf_matrix[0]
            resume_vectors = tfidf_matrix[1:]
        except Exception as e:
            logger.error(f"TF-IDF vectorization failed: {e}")
            # Fallback: return unranked
            return [
                {
                    "rank": i + 1,
                    "filename": r["filename"],
                    "final_score": 0.0,
                    "error": f"TF-IDF failed: {str(e)}",
                }
                for i, r in enumerate(preprocessed_resumes)
            ]

        # Compute similarities
        similarities = cosine_similarity(resume_vectors, jd_vector).flatten()

        # Rank each candidate
        results = []
        for i, resume in enumerate(preprocessed_resumes):
            # Skill matching
            skill_result = self.skill_service.compute_skill_match(
                resume["clean_text"], jd_clean
            )

            # Category prediction
            category_result = self.model_service.predict_category(resume["clean_text"])

            # Category alignment
            alignment = self.model_service.compute_category_alignment(
                category_result.get("predicted_category", "unknown"),
                jd_category,
                category_result.get("confidence", 0.0),
                jd_confidence,
            )

            # Final score
            tfidf_score = float(similarities[i]) if i < len(similarities) else 0.0
            skill_score = skill_result["match_score"]
            confidence = category_result.get("confidence", 0.0)

            final_score = (
                WEIGHT_TFIDF * tfidf_score +
                WEIGHT_SKILL * skill_score +
                WEIGHT_CATEGORY * alignment +
                WEIGHT_CONFIDENCE * confidence
            )

            result = RankingResult(
                candidate_id=i,
                filename=resume["filename"],
                raw_text=resume["raw_text"],
                preprocessed_text=resume["clean_text"],
                tfidf_score=tfidf_score,
                skill_result=skill_result,
                category_result=category_result,
                jd_category=jd_category,
                jd_confidence=jd_confidence,
                final_score=final_score,
                rank=0,  # Will be set after sorting
            )
            results.append(result)

        # Sort by final score descending
        results.sort(key=lambda x: x.final_score, reverse=True)

        # Assign ranks
        for i, r in enumerate(results):
            r.rank = i + 1

        # Return as dicts
        return [r.to_dict() for r in results]

    def score_single(
        self,
        resume_text: str,
        job_description: str,
    ) -> Dict:
        """
        Score a single resume against a job description.

        Args:
            resume_text: Raw resume text
            job_description: Raw job description text

        Returns:
            Single ranking result dictionary
        """
        results = self.rank_candidates(
            [{"filename": "single_resume", "text": resume_text}],
            job_description,
        )
        return results[0] if results else {}


def get_ranking_service() -> RankingService:
    """Factory function to get a RankingService instance."""
    return RankingService()
