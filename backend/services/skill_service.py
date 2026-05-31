"""
Skill Service

Handles skill extraction from text, skill matching between resumes and job descriptions,
and skill database management.
"""

import json
import logging
import os
from typing import Dict, List, Set, Tuple

logger = logging.getLogger(__name__)

# Default path to skills database
DEFAULT_SKILLS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "skills_database.json",
)


class SkillService:
    """Service for extracting and matching skills from text."""

    def __init__(self, skills_path: str = None):
        """
        Initialize the SkillService with a skills database.

        Args:
            skills_path: Path to the skills_database.json file.
                        Defaults to the bundled skills database.
        """
        self.skills_path = skills_path or DEFAULT_SKILLS_PATH
        self.skill_categories = {}
        self.all_skills = []
        self.skill_set = set()
        self._skill_index = {}  # Maps lowercase skill -> original skill

        self._load_skills()

    def _load_skills(self) -> None:
        """Load skills from the JSON database."""
        try:
            if os.path.exists(self.skills_path):
                with open(self.skills_path, "r", encoding="utf-8") as f:
                    self.skill_categories = json.load(f)
            else:
                logger.warning(f"Skills database not found at {self.skills_path}. Using default skills.")
                self.skill_categories = self._get_default_skills()
        except Exception as e:
            logger.error(f"Error loading skills database: {e}. Using default skills.")
            self.skill_categories = self._get_default_skills()

        # Build flat list and set for fast lookup
        for category, skills in self.skill_categories.items():
            for skill in skills:
                self.all_skills.append(skill)
                self.skill_set.add(skill.lower())
                self._skill_index[skill.lower()] = skill

        logger.info(f"Loaded {len(self.all_skills)} skills from {len(self.skill_categories)} categories")

    def _get_default_skills(self) -> Dict[str, List[str]]:
        """Return a minimal default skill set if the database file is missing."""
        return {
            "programming_languages": [
                "Python", "Java", "C++", "JavaScript", "TypeScript", "Go", "Rust",
                "Ruby", "Scala", "R", "PHP", "Kotlin", "Swift", "SQL",
            ],
            "machine_learning_ai": [
                "Machine Learning", "Deep Learning", "NLP", "TensorFlow", "PyTorch",
                "scikit-learn", "Keras", "Computer Vision", "Reinforcement Learning",
            ],
            "frameworks_libraries": [
                "Pandas", "NumPy", "FastAPI", "Flask", "Django", "React", "Vue",
                "Angular", "Bootstrap", "Docker", "Kubernetes",
            ],
            "cloud_devops": [
                "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
                "CI/CD", "Jenkins", "GitHub Actions",
            ],
            "databases": [
                "MySQL", "PostgreSQL", "MongoDB", "Redis", "Elasticsearch",
                "SQLite", "Oracle",
            ],
            "tools": [
                "Git", "Linux", "Jira", "Tableau", "Power BI", "Excel",
            ],
        }

    def extract_skills(self, text: str) -> List[str]:
        """
        Extract skills from text using exact and partial matching.

        Args:
            text: Input text (should be preprocessed or raw)

        Returns:
            List of matched skills (original casing from database)
        """
        if not text:
            return []

        text_lower = text.lower()
        matched = set()

        # Multi-word skills first (to avoid partial matches)
        sorted_skills = sorted(self.all_skills, key=lambda s: len(s.split()), reverse=True)

        for skill in sorted_skills:
            skill_lower = skill.lower()
            # Check for whole word/phrase match
            if skill_lower in text_lower:
                # Verify it's a whole word match for single-word skills
                if " " in skill:
                    matched.add(skill)
                else:
                    # For single-word skills, ensure word boundary
                    import re
                    pattern = r"(?<!\w)" + re.escape(skill_lower) + r"(?!\w)"
                    if re.search(pattern, text_lower):
                        matched.add(skill)

        return sorted(list(matched))

    def compute_skill_match(
        self,
        resume_text: str,
        job_description_text: str,
    ) -> Dict:
        """
        Compute skill match between a resume and job description.

        Args:
            resume_text: Preprocessed or raw resume text
            job_description_text: Preprocessed or raw job description text

        Returns:
            Dictionary with matched_skills, missing_skills, match_score, etc.
        """
        resume_skills = set(self.extract_skills(resume_text))
        jd_skills = set(self.extract_skills(job_description_text))

        matched = sorted(list(resume_skills & jd_skills))
        missing = sorted(list(jd_skills - resume_skills))
        extra = sorted(list(resume_skills - jd_skills))

        # Calculate match score
        if len(jd_skills) > 0:
            match_score = len(matched) / len(jd_skills)
        else:
            match_score = 0.0

        return {
            "resume_skills": sorted(list(resume_skills)),
            "jd_skills": sorted(list(jd_skills)),
            "matched_skills": matched,
            "missing_skills": missing,
            "extra_skills": extra,
            "match_score": round(match_score, 4),
            "num_matched": len(matched),
            "num_required": len(jd_skills),
            "num_missing": len(missing),
        }

    def get_skills_by_category(self, category: str) -> List[str]:
        """Get skills for a specific category."""
        return self.skill_categories.get(category, [])

    def get_all_categories(self) -> List[str]:
        """Get all skill category names."""
        return list(self.skill_categories.keys())

    def get_all_skills(self) -> List[str]:
        """Get all skills as a flat list."""
        return self.all_skills.copy()


def get_skill_service() -> SkillService:
    """Factory function to get a SkillService instance."""
    return SkillService()
