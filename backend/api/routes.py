"""
API Routes for the Resume Screening System

Provides endpoints for:
- Health check
- Resume parsing
- Candidate ranking
- Single resume scoring
- Skills database
- Model information
- Artifacts information
"""

import logging
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.schemas import (
    ArtifactsInfoResponse,
    ArtifactDetail,
    HealthResponse,
    ModelInfoResponse,
    ParseResumeResponse,
    RankCandidatesRequest,
    RankCandidatesResponse,
    RankedCandidate,
    ScoreBreakdown,
    ScoreSingleRequest,
    ScoreSingleResponse,
    SkillsResponse,
)
from backend.services.model_service import get_model_service
from backend.services.parser_service import parse_resume
from backend.services.ranking_service import get_ranking_service
from backend.services.skill_service import get_skill_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")
model_service = get_model_service()
ranking_service = get_ranking_service()
skill_service = get_skill_service()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check():
    """Health check endpoint to verify API and model status."""
    return HealthResponse(
        status="healthy",
        model_loaded=model_service.is_loaded,
    )


@router.post("/parse-resume", response_model=ParseResumeResponse, tags=["parsing"])
async def parse_resume_endpoint(file: UploadFile = File(...)):
    """
    Parse a resume file (PDF, DOCX, or TXT) and extract text.

    Returns structured parsing results including extracted text preview,
    word count, and detected contact information.
    """
    try:
        content = await file.read()
        result = parse_resume(content, file.filename)

        return ParseResumeResponse(
            filename=result.filename,
            file_type=result.file_type,
            file_size_bytes=result.file_size_bytes,
            word_count=result.word_count,
            char_count=result.char_count,
            email=result.email,
            phone=result.phone,
            text_preview=result.text[:500] if result.text else "",
            success=result.success,
            error_message=result.error_message,
        )
    except Exception as e:
        logger.error(f"Error in parse_resume_endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse resume: {str(e)}")


@router.post("/rank-candidates", response_model=RankCandidatesResponse, tags=["ranking"])
async def rank_candidates(request: RankCandidatesRequest):
    """
    Rank multiple candidates against a job description.

    Computes final scores using:
    - 55% TF-IDF cosine similarity
    - 20% Skill match score
    - 15% Category alignment
    - 10% Classifier confidence
    """
    try:
        if not request.resumes:
            raise HTTPException(status_code=400, detail="No resumes provided")

        if not request.job_description or len(request.job_description.strip()) < 10:
            raise HTTPException(status_code=400, detail="Job description too short (min 10 chars)")

        results = ranking_service.rank_candidates(
            [r.model_dump() for r in request.resumes],
            request.job_description,
        )

        # Get JD category info
        jd_cat_result = model_service.predict_category(request.job_description)

        # Build response
        ranked_candidates = []
        for r in results:
            sb = r.get("score_breakdown", {})
            ranked_candidates.append(RankedCandidate(
                rank=r.get("rank", 0),
                candidate_id=r.get("candidate_id", 0),
                filename=r.get("filename", ""),
                final_score=r.get("final_score", 0.0),
                score_breakdown=ScoreBreakdown(
                    tfidf_similarity=sb.get("tfidf_similarity", 0.0),
                    skill_match_score=sb.get("skill_match_score", 0.0),
                    category_alignment=sb.get("category_alignment", 0.0),
                    classifier_confidence=sb.get("classifier_confidence", 0.0),
                    weighted_tfidf=sb.get("weighted_tfidf", 0.0),
                    weighted_skill=sb.get("weighted_skill", 0.0),
                    weighted_category=sb.get("weighted_category", 0.0),
                    weighted_confidence=sb.get("weighted_confidence", 0.0),
                ),
                similarity_score=r.get("similarity_score", 0.0),
                matched_skills=r.get("matched_skills", []),
                missing_skills=r.get("missing_skills", []),
                extra_skills=r.get("extra_skills", []),
                predicted_category=r.get("predicted_category", "unknown"),
                category_confidence=r.get("category_confidence", 0.0),
                jd_category=r.get("jd_category", "unknown"),
                summary=r.get("summary", ""),
                explanation=r.get("explanation", ""),
            ))

        return RankCandidatesResponse(
            results=ranked_candidates,
            jd_category=jd_cat_result.get("predicted_category", "unknown"),
            jd_confidence=jd_cat_result.get("confidence", 0.0),
            total_candidates=len(request.resumes),
            ranking_formula=(
                "Final Score = 0.55 * TF-IDF + 0.20 * Skill Match "
                "+ 0.15 * Category Alignment + 0.10 * Classifier Confidence"
            ),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in rank_candidates: {e}")
        raise HTTPException(status_code=500, detail=f"Ranking failed: {str(e)}")


@router.post("/score-single", response_model=ScoreSingleResponse, tags=["ranking"])
async def score_single(request: ScoreSingleRequest):
    """
    Score a single resume against a job description.

    Returns detailed scoring breakdown including skill matches,
    category prediction, and confidence scores.
    """
    try:
        result = ranking_service.score_single(
            request.resume_text,
            request.job_description,
        )

        if not result:
            raise HTTPException(status_code=500, detail="Scoring produced no result")

        sb = result.get("score_breakdown", {})
        return ScoreSingleResponse(
            rank=result.get("rank", 1),
            final_score=result.get("final_score", 0.0),
            score_breakdown=ScoreBreakdown(
                tfidf_similarity=sb.get("tfidf_similarity", 0.0),
                skill_match_score=sb.get("skill_match_score", 0.0),
                category_alignment=sb.get("category_alignment", 0.0),
                classifier_confidence=sb.get("classifier_confidence", 0.0),
                weighted_tfidf=sb.get("weighted_tfidf", 0.0),
                weighted_skill=sb.get("weighted_skill", 0.0),
                weighted_category=sb.get("weighted_category", 0.0),
                weighted_confidence=sb.get("weighted_confidence", 0.0),
            ),
            similarity_score=result.get("similarity_score", 0.0),
            matched_skills=result.get("matched_skills", []),
            missing_skills=result.get("missing_skills", []),
            predicted_category=result.get("predicted_category", "unknown"),
            category_confidence=result.get("category_confidence", 0.0),
            jd_category=result.get("jd_category", "unknown"),
            explanation=result.get("explanation", ""),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in score_single: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")


@router.get("/skills", response_model=SkillsResponse, tags=["skills"])
async def get_skills():
    """Get the complete skills database."""
    try:
        categories = skill_service.get_all_categories()
        skills_by_cat = {}
        for cat in categories:
            skills_by_cat[cat] = skill_service.get_skills_by_category(cat)

        return SkillsResponse(
            total_skills=len(skill_service.get_all_skills()),
            categories=categories,
            skills_by_category=skills_by_cat,
        )
    except Exception as e:
        logger.error(f"Error in get_skills: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load skills: {str(e)}")


@router.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
async def get_model_info():
    """Get information about the loaded classifier model."""
    try:
        info = model_service.get_model_info()
        return ModelInfoResponse(
            loaded=info["loaded"],
            num_categories=info["num_categories"],
            categories=info["categories"],
            metrics=info.get("metrics", {}),
            model_path=info.get("model_path"),
            vectorizer_path=info.get("vectorizer_path"),
        )
    except Exception as e:
        logger.error(f"Error in get_model_info: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")


@router.get("/artifacts-info", response_model=ArtifactsInfoResponse, tags=["system"])
async def get_artifacts_info():
    """Get information about available model artifacts."""
    try:
        artifacts_data = model_service.get_artifacts_info()
        artifacts = {
            name: ArtifactDetail(exists=detail["exists"], size_bytes=detail["size_bytes"])
            for name, detail in artifacts_data.items()
        }
        return ArtifactsInfoResponse(artifacts=artifacts)
    except Exception as e:
        logger.error(f"Error in get_artifacts_info: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get artifacts info: {str(e)}")
