"""CRUD operations for analyses and their related skills and suggestions."""

from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.orm import selectinload

from database.connection import get_session
from database.models import Analysis, MatchedSkill, MissingSkill, Suggestion


def save_analysis(
    *,
    resume_filename: str,
    job_description: str,
    extracted_resume_text: str,
    match_score: float | None,
    skill_coverage: float | None,
    text_similarity: float | None,
    matched_skills: list[str],
    missing_skills: list[str],
    suggestions: list[str],
) -> int:
    """Save one completed analysis with all related records; return its id."""
    analysis = Analysis(
        resume_filename=resume_filename,
        job_description=job_description,
        extracted_resume_text=extracted_resume_text,
        match_score=match_score,
        skill_coverage=skill_coverage,
        text_similarity=text_similarity,
        matched_skills=[MatchedSkill(skill_name=name) for name in matched_skills],
        missing_skills=[MissingSkill(skill_name=name) for name in missing_skills],
        suggestions=[Suggestion(suggestion_text=text) for text in suggestions],
    )
    with get_session() as session:
        session.add(analysis)
        session.flush()
        return int(analysis.id)


def _with_children():
    return (
        select(Analysis)
        .options(
            selectinload(Analysis.matched_skills),
            selectinload(Analysis.missing_skills),
            selectinload(Analysis.suggestions),
        )
        .order_by(Analysis.created_at.desc(), Analysis.id.desc())
    )


def get_all_analyses() -> list[Analysis]:
    """Retrieve all previous analyses, newest first, with related records loaded."""
    with get_session() as session:
        return list(session.scalars(_with_children()).all())


def get_analysis(analysis_id: int) -> Analysis | None:
    """Retrieve a single analysis by id with its related records."""
    with get_session() as session:
        return session.scalars(
            _with_children().where(Analysis.id == analysis_id)
        ).first()


def delete_analysis(analysis_id: int) -> bool:
    """Delete one analysis; related skills and suggestions cascade automatically.

    Returns True if an analysis was deleted, False if the id did not exist.
    """
    with get_session() as session:
        result = session.execute(delete(Analysis).where(Analysis.id == analysis_id))
        return result.rowcount > 0
