"""SQLAlchemy ORM models for ResumeIQ (PostgreSQL)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all ResumeIQ tables."""


class Analysis(Base):
    """One completed resume-to-job-description analysis."""

    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    resume_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    job_description: Mapped[str] = mapped_column(Text, nullable=False)
    extracted_resume_text: Mapped[str] = mapped_column(Text, nullable=False)
    match_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    skill_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    text_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    matched_skills: Mapped[list[MatchedSkill]] = relationship(
        "MatchedSkill", back_populates="analysis", cascade="all, delete-orphan", passive_deletes=True
    )
    missing_skills: Mapped[list[MissingSkill]] = relationship(
        "MissingSkill", back_populates="analysis", cascade="all, delete-orphan", passive_deletes=True
    )
    suggestions: Mapped[list[Suggestion]] = relationship(
        "Suggestion", back_populates="analysis", cascade="all, delete-orphan", passive_deletes=True
    )


class MatchedSkill(Base):
    """A skill found in both the resume and the job description."""

    __tablename__ = "matched_skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    skill_name: Mapped[str] = mapped_column(String(120), nullable=False)

    analysis: Mapped[Analysis] = relationship("Analysis", back_populates="matched_skills")


class MissingSkill(Base):
    """A required job-description skill absent from the resume."""

    __tablename__ = "missing_skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    skill_name: Mapped[str] = mapped_column(String(120), nullable=False)

    analysis: Mapped[Analysis] = relationship("Analysis", back_populates="missing_skills")


class Suggestion(Base):
    """One suggestion generated for an analysis."""

    __tablename__ = "suggestions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    suggestion_text: Mapped[str] = mapped_column(Text, nullable=False)

    analysis: Mapped[Analysis] = relationship("Analysis", back_populates="suggestions")
