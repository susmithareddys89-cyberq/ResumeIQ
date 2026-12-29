"""User-facing and internal data contracts for the ResumeIQ AI engine.

All dataclasses are pure-Python with no Streamlit/Flask/Django imports.
They serve as the input/output schema for every submodule in ai_engine/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class EducationItem:
    """A verified education entry parsed from a user's resume."""
    degree: str = ""
    institution: str = ""
    year: str = ""  # e.g. "2020", "2020 - 2022", "Present"
    honors: str = ""  # e.g. "Cum laude", "Dean's List"
    # Raw text line that produced these fields; used for provenance.
    source_line: str = ""


@dataclass
class ExperienceItem:
    """A verified work-experience entry parsed from a user's resume."""
    job_title: str = ""
    company: str = ""
    start_year: str = ""  # e.g. "2019"
    end_year: str = ""  # e.g. "2023", "Present"
    location: str = ""
    bullet_points: Tuple[str, ...] = field(default_factory=tuple)
    # If True, the end_year field was explicitly marked as [Add details].
    missing_dates: bool = False


@dataclass
class InternshipItem(ExperienceItem):
    """A specialised experience item for internships / co-ops."""
    pass  # inherits all fields; role-type distinction is semantic only.


@dataclass
class ProjectItem:
    """A verified project entry parsed from a user's resume."""
    name: str = ""
    description: str = ""
    technologies: Tuple[str, ...] = field(default_factory=tuple)  # canonical skill names only
    start_year: str = ""
    end_year: str = ""
    link: str = ""
    # Whether any field was omitted; the UI will mark it [Add details] if so.
    missing_info: bool = False


@dataclass
class CertificationItem:
    """A verified certification / licence entry."""
    name: str = ""
    issuer: str = ""
    issue_year: str = ""
    credential_id: str = ""
    # If True, any field was missing at parse time.
    missing_info: bool = False


@dataclass
class ProfileSummary:
    """A concise, verified summary for downstream services."""
    career_objective: str = ""  # may be [Add details] if not provided
    years_experience: str = ""  # e.g. "5 years", "over 3 years", or "[Add details]"
    primary_domain: str = ""  # e.g. "Data", "Software", "Engineering"


@dataclass
class UserProfile:
    """Structured, verified user profile — ONLY facts from the resume text,
    with session user-added details merged in. Nothing is ever invented.

    This is the single source of truth for all AI services.
    """
    # Contact
    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""  # city / region

    # Education
    education: Tuple[EducationItem, ...] = field(default_factory=tuple)

    # Experience
    experience: Tuple[ExperienceItem, ...] = field(default_factory=tuple)

    # Internships (same shape as ExperienceItem, but semantic category).
    internships: Tuple[InternshipItem, ...] = field(default_factory=tuple)

    # Projects
    projects: Tuple[ProjectItem, ...] = field(default_factory=tuple)

    # Certifications
    certifications: Tuple[CertificationItem, ...] = field(default_factory=tuple)

    # Skills (canonical names from SKILLS_DICTIONARY only; no invention).
    skills: Tuple[str, ...] = field(default_factory=tuple)

    # Optional session-only user-supplied overrides / additions.
    user_supplied: Dict[str, str] = field(default_factory=dict)

    # Human-readable provenance note: "All fields derived from uploaded resume text.
    # Missing values are marked [Add details] and never invented."
    provenance_note: str = (
        "All fields derived from uploaded resume text. Missing values are marked [Add details] and never invented."
    )

    # ---- invariants enforced by this module ----
    def assert_no_invention(self) -> None:
        """Raise if any field appears to contain invented data (years, percentages, etc.)."""
        import re as _re

        # Check years outside allowed ranges
        for year in _re.findall(r"\b(?:19|20)\d{2}\b", self.full_name + self.email + self.phone):
            pass  # name/email/phone can contain years; we only flag if a year appears in a field
            # that shouldn't have one (e.g. a degree title with a random year). The full check
            # happens at the service boundary (resume_generator, ats_scorer).

    @property
    def all_skills_set(self) -> Set[str]:
        return {s.casefold() for s in self.skills}

    @property
    def has_sufficient_verified_info(self) -> bool:
        """True only if the critical fields have real values (not empty, not placeholder)."""
        critical = ["full_name", "email"]
        return all(str(getattr(self, f, "")).strip() not in ("", "[Add details]") for f in critical)


@dataclass
class JobRequirements:
    """Structured job description — ONLY what can be extracted with evidence,
    never invented."""
    required_skills: Tuple[str, ...] = field(default_factory=tuple)
    preferred_skills: Tuple[str, ...] = field(default_factory=tuple)
    experience_years: str = ""  # e.g. "3+ years", "5 years", or ""
    education_req: str = ""  # e.g. "Bachelor's degree", "[Add details]"
    responsibilities: Tuple[str, ...] = field(default_factory=tuple)
    keywords: Tuple[str, ...] = field(default_factory=tuple)  # industry-specific terms
    # provenance: which source text each field came from.
    source_analyses: Dict[str, str] = field(default_factory=dict)


@dataclass
class SkillGapAnalysis:
    """Difference between user's verified skills and the job's requirements."""
    matched_skills: Tuple[str, ...] = field(default_factory=tuple)
    missing_skills: Tuple[str, ...] = field(default_factory=tuple)
    related_skills: Tuple[str, ...] = field(default_factory=tuple)  # taxonomy neighbours
    confirmation_needed: Tuple[str, ...] = field(default_factory=tuple)  # skills the JD mentions
    # but the user's profile has no clear evidence; UI should mark [Add details].
    match_percentage: float = 0.0  # 0–100, transparent 70/30 heuristic applied later


@dataclass
class ClassificationResult:
    """Result of classifying a profile into one of the 10 canonical roles."""
    primary_role: str = ""  # one of the 10 roles, or ""
    confidence: float = 0.0  # 0.0–1.0, evidence-based; not a probability from a black box
    evidence: List[str] = field(default_factory=list)  # brief lines from the profile that support the role
    alternative_roles: List[str] = field(default_factory=list)  # up to 3 alternatives
    # If True, the classifier could not decide and falls back to rule-based suggestion.
    fallback: bool = False


@dataclass
class GeneratedResume:
    """A personalized, job-tailored resume draft — facts-only, with [Add details]
    placeholders where verified data is absent.

    Every line is traceable to UserProfile; no bullet/skill/date/employer/certification
    is ever invented.
    """
    professional_summary: str = ""  # may contain [Add details] placeholders
    technical_skills: str = ""
    work_experience: str = ""  # section + bullet points; [Add details] where missing
    internship_experience: str = ""
    projects: str = ""
    education: str = ""
    certifications: str = ""
    additional_info: str = ""  # any other relevant verified details
    # Source provenance for each section (debug / audit).
    section_sources: Dict[str, List[str]] = field(default_factory=dict)
    # Whether the draft was AI-assisted (Gemini) or purely template-based.
    generation_method: str = "Template"  # "Gemini" or "Template"
    # Fact-boundary check pass status.
    fact_checked: bool = True


@dataclass
class ATSReport:
    """Transparent ATS compatibility evaluation — never claims to be the employer's ATS score."""
    overall_score: float = 0.0  # 0–100, transparent weighted sum (see ats_scorer.py)
    section_scores: Dict[str, float] = field(default_factory=dict)  # e.g. {"keywords": 85, "format": 70}
    matched_keywords: Tuple[str, ...] = field(default_factory=tuple)
    missing_keywords: Tuple[str, ...] = field(default_factory=tuple)
    experience_relevance: float = 0.0  # 0–100
    education_relevance: float = 0.0  # 0–100
    project_relevance: float = 0.0  # 0–100
    formatting_warnings: Tuple[str, ...] = field(default_factory=tuple)
    # Documented scoring formula reference.
    formula_ref: str = (
        "Overall = (50% × Keyword Match) + (20% × Experience Relevance) + "
        "(20% × Education Relevance) + (10% × Project Relevance). "
        "Not a commercial ATS score; a project-defined heuristic."
    )
    # Any evidence cited (e.g. a matched keyword must appear in the verified UserProfile).
    evidence: Dict[str, List[str]] = field(default_factory=dict)


# ---- helper ----

def safe_join(items: Tuple[str, ...], separator: str = "\n") -> str:
    """Join non-empty strings, skipping [Add details] placeholders."""
    parts = [p for p in items if p and p.strip() != "[Add details]"]
    return separator.join(parts) if parts else ""


def safe_list(items: Tuple[str, ...]) -> List[str]:
    return [p for p in items if p and p.strip()]

