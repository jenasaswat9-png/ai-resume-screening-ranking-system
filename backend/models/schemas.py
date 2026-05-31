"""
Pydantic Models for API Request/Response Validation
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# Health Check
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "1.0.0"


# Resume Parse
class ParseResumeRequest(BaseModel):
    # File upload is handled via UploadFile, not JSON
    pass


class ParseResumeResponse(BaseModel):
    filename: str
    file_type: str
    file_size_bytes: int
    word_count: int
    char_count: int
    email: Optional[str] = None
    phone: Optional[str] = None
    text_preview: str
    success: bool
    error_message: Optional[str] = None


# Candidate Ranking
class CandidateInput(BaseModel):
    filename: str
    text: str


class RankCandidatesRequest(BaseModel):
    resumes: List[CandidateInput]
    job_description: str = Field(..., min_length=10, description="Job description text")


class ScoreBreakdown(BaseModel):
    tfidf_similarity: float
    skill_match_score: float
    category_alignment: float
    classifier_confidence: float
    weighted_tfidf: float
    weighted_skill: float
    weighted_category: float
    weighted_confidence: float


class RankedCandidate(BaseModel):
    rank: int
    candidate_id: int
    filename: str
    final_score: float
    score_breakdown: ScoreBreakdown
    similarity_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    extra_skills: List[str]
    predicted_category: str
    category_confidence: float
    jd_category: str
    summary: str
    explanation: str


class RankCandidatesResponse(BaseModel):
    results: List[RankedCandidate]
    jd_category: str
    jd_confidence: float
    total_candidates: int
    ranking_formula: str


# Single Score
class ScoreSingleRequest(BaseModel):
    resume_text: str = Field(..., min_length=50, description="Full resume text")
    job_description: str = Field(..., min_length=10, description="Job description text")


class ScoreSingleResponse(BaseModel):
    rank: int
    final_score: float
    score_breakdown: ScoreBreakdown
    similarity_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    predicted_category: str
    category_confidence: float
    jd_category: str
    explanation: str


# Skills
class SkillsResponse(BaseModel):
    total_skills: int
    categories: List[str]
    skills_by_category: Dict[str, List[str]]


# Model Info
class ModelInfoResponse(BaseModel):
    loaded: bool
    num_categories: int
    categories: List[str]
    metrics: Dict
    model_path: Optional[str]
    vectorizer_path: Optional[str]


# Artifacts Info
class ArtifactDetail(BaseModel):
    exists: bool
    size_bytes: int


class ArtifactsInfoResponse(BaseModel):
    artifacts: Dict[str, ArtifactDetail]
