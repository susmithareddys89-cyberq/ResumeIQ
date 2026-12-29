"""Transparent 70% skill coverage + 30% TF-IDF similarity scoring."""

from __future__ import annotations

from dataclasses import dataclass

from config import SKILL_COVERAGE_WEIGHT, TEXT_SIMILARITY_WEIGHT
from backend.similarity_engine import calculate_text_similarity
from backend.skill_matcher import detect_skills, match_skills
from backend.text_preprocessor import preprocess_text

NO_REQUIREMENTS_MESSAGE = (
    "No identifiable job requirements (recognized skills) were found in this job "
    "description, so the match score cannot be meaningfully calculated. Add more "
    "specific skill requirements to the job description, or extend "
    "SKILLS_DICTIONARY in backend/skill_matcher.py."
)


@dataclass
class AnalysisOutput:
    """Complete, transparent result of comparing a resume with a job description."""

    resume_text: str
    job_description: str
    matched_skills: list[str]
    missing_skills: list[str]
    skill_coverage: float | None
    text_similarity: float
    final_score: float | None
    explanation: str


def calculate_skill_coverage(matched_skills: list[str], required_skills: list[str]) -> float:
    """Return skill coverage as a percentage between 0 and 100."""
    required = set(required_skills)
    if not required:
        return 0.0
    matched = set(matched_skills) & required
    return round((len(matched) / len(required)) * 100, 2)


def calculate_final_score(skill_coverage: float, text_similarity: float) -> float:
    """Final Score = (70% x Skill Coverage) + (30% x Text Similarity)."""
    return round(
        (skill_coverage * SKILL_COVERAGE_WEIGHT)
        + (text_similarity * TEXT_SIMILARITY_WEIGHT),
        2,
    )


def analyze_resume(resume_text: str, job_description_text: str) -> AnalysisOutput:
    """Run skill matching, TF-IDF similarity, and the transparent final score."""
    resume_clean = preprocess_text(resume_text)
    jd_clean = preprocess_text(job_description_text)
    if not resume_clean:
        raise ValueError("Resume text is empty; cannot analyze this file.")
    if not jd_clean:
        raise ValueError("Job description is empty; please paste a job description.")

    required_skills = detect_skills(jd_clean)
    matched_skills, missing_skills = match_skills(resume_clean, jd_clean)
    similarity = calculate_text_similarity(resume_clean, jd_clean)

    if not required_skills:
        return AnalysisOutput(
            resume_text=resume_clean,
            job_description=jd_clean,
            matched_skills=[],
            missing_skills=[],
            skill_coverage=None,
            text_similarity=similarity,
            final_score=None,
            explanation=NO_REQUIREMENTS_MESSAGE,
        )

    coverage = calculate_skill_coverage(matched_skills, required_skills)
    final_score = calculate_final_score(coverage, similarity)
    explanation = (
        f"Final Score = (70% x {coverage:.1f} skill coverage) + "
        f"(30% x {similarity:.1f} TF-IDF similarity) = {final_score:.1f}/100. "
        "This is a transparent heuristic, not a commercial ATS score or a "
        "prediction of hiring success."
    )
    return AnalysisOutput(
        resume_text=resume_clean,
        job_description=jd_clean,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        skill_coverage=coverage,
        text_similarity=similarity,
        final_score=final_score,
        explanation=explanation,
    )
