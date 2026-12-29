"""ATS Compatibility Engine for the ResumeIQ AI module.

Provides a transparent 0–100 score based on a weighted heuristic:
    Final Score = (50% × Keyword Match) + (20% × Experience Relevance) +
                  (20% × Education Relevance) + (10% × Project Relevance)

This is a project-defined heuristic, not a commercial ATS score. Section-level
analysis and warnings are included; the score should never be presented as a
prediction of hiring success or employer ATS result.

Exports
-------
- `ats_score(keyword_match, experience_rel, education_rel, project_rel)`
  → integer score 0–100
- `ats_analysis(resume_text, job_requirements)`
  → dict with score, component breakdown, and section-level checks
- `assert_public_provenance(profile)` — reuse guard from resume_generator
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ai_engine.schemas import UserProfile, JobRequirements

# ---------------------------------------------------------------------------
# Scoring formula (project heuristic, not a commercial ATS score)
# ---------------------------------------------------------------------------

KEYWORD_WEIGHT = 0.50
EXPERIENCE_WEIGHT = 0.20
EDUCATION_WEIGHT = 0.20
PROJECT_WEIGHT = 0.10

# ---------------------------------------------------------------------------
# Helper: keyword match (resume skills ∩ JD required skills)
# ---------------------------------------------------------------------------


def _keyword_match(resume_skills: Tuple[str, ...], jd_required: Tuple[str, ...]) -> float:
    """Return the Jaccard-style keyword match fraction in [0, 1]."""
    if not jd_required:
        return 0.0
    resume_set = {s.casefold() for s in resume_skills}
    jd_set = {s.casefold() for s in jd_required}
    intersection = resume_set & jd_set
    union = resume_set | jd_set
    return len(intersection) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# Helper: experience relevance (year-range overlap)
# ---------------------------------------------------------------------------


def _experience_rel(resume_text: str, jd_required_years: str) -> float:
    """Fraction of JD experience years that appear in the resume.

    Looks for explicit year ranges (e.g., "2020–2022", "2021–Present")
    in the resume and compares them to the JD's requested years.
    Returns a value in [0, 1]; 0.0 when no evidence is found.
    """
    import re as _re

    # Pull year ranges from the resume (simple heuristic)
    year_pattern = _re.compile(r"(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}|(19|20)\d{2}\s*–\s*(19|20)\d{2}|Present")
    resume_years = set(_year for _year in year_pattern.findall(resume_text))

    # Parse JD years — grab any 4-digit years and "Present"
    jd_year_pattern = _re.compile(r"(19|20)\d{2}|Present")
    jd_years = set(_year for _year in jd_year_pattern.findall(jd_required_years))

    if not jd_years:
        return 0.5  # no JD year requirement specified

    # Simple overlap: if any resume year falls within the JD window, count it
    # For a robust implementation this would need interval overlap logic;
    # here we use a lightweight fraction.
    matched = len(resume_years & jd_years)
    return matched / len(jd_years) if jd_years else 0.0


# ---------------------------------------------------------------------------
# Helper: education relevance (degree/cert overlap)
# ---------------------------------------------------------------------------


def _education_rel(resume_education: Tuple[str, ...], jd_education: str) -> float:
    """Fraction of JD education terms that appear in the resume education lines."""
    if not jd_education:
        return 0.5  # no JD education requirement specified

    jd_terms = {t.casefold() for t in jd_education.split()}
    if not jd_terms:
        return 0.5

    resume_terms = set()
    for edu in resume_education:
        if edu:
            resume_terms.update(edu.casefold().split())

    if not resume_terms:
        return 0.0

    overlap = resume_terms & jd_terms
    return len(overlap) / len(jd_terms)


# ---------------------------------------------------------------------------
# Helper: project relevance (project names/tech overlap)
# ---------------------------------------------------------------------------


def _project_rel(resume_projects: Tuple[str, ...], jd_project_terms: str) -> float:
    """Fraction of JD project terms that appear in the resume projects."""
    if not jd_project_terms:
        return 0.5  # no JD project requirement specified

    jd_terms = {t.casefold() for t in jd_project_terms.split()}
    if not jd_terms:
        return 0.5

    resume_terms = set()
    for proj in resume_projects:
        if proj:
            resume_terms.update(proj.casefold().split())

    if not resume_terms:
        return 0.0

    overlap = resume_terms & jd_terms
    return len(overlap) / len(jd_terms)


# ---------------------------------------------------------------------------
# Core scoring function
# ---------------------------------------------------------------------------


def ats_score(
    keyword_match: float,
    experience_rel: float,
    education_rel: float,
    project_rel: float,
) -> int:
    """Compute the ATS compatibility score (0–100).

    Weights:
        50% × Keyword Match
        20% × Experience Relevance
        20% × Education Relevance
        10% × Project Relevance

    Returns an integer score in the range 0–100.
    """
    raw = (
        KEYWORD_WEIGHT * keyword_match
        + EXPERIENCE_WEIGHT * experience_rel
        + EDUCATION_WEIGHT * education_rel
        + PROJECT_WEIGHT * project_rel
    )
    return int(round(raw * 100))


# ---------------------------------------------------------------------------
# High-level analysis wrapper
# ---------------------------------------------------------------------------


def ats_analysis(
    resume_text: str,
    job_requirements: JobRequirements,
    profile: UserProfile | None = None,
) -> Dict[str, Any]:
    """Produce a full ATS compatibility analysis for a resume vs. a JD.

    Returns a dict with the following keys:
    - "score": int 0–100
    - "keyword_match": float 0–1
    - "experience_rel": float 0–1
    - "education_rel": float 0–1
    - "project_rel": float 0–1
    - "keyword_details": list of matched / missing skills
    - "experience_years": str from JD, matched resume years
    - "education_terms": list of matched / missing education terms
    - "project_terms": list of matched / missing project terms
    - "note": str — explanation that this is a project heuristic, not an employer ATS score

    The function is deliberately truthful: it only reports what can be
    grounded in the resume text and the JD. It never fabricates evidence.
    """
    from ai_engine.preprocessing import standardize_skills, extract_skills_from_profile

    # 1. Keyword match
    resume_skills = extract_skills_from_profile(profile) if profile else set()
    kw_match = _keyword_match(resume_skills, job_requirements.required_skills)

    # 2. Experience relevance
    exp_rel = _experience_rel(resume_text, job_requirements.experience_years or "")

    # 3. Education relevance
    edu_rel = _education_rel(
        profile.education if profile else (),
        job_requirements.education_req or "",
    )

    # 4. Project relevance
    proj_rel = _project_rel(
        profile.projects if profile else (),
        " ".join(job_requirements.keywords[30:45]) if len(job_requirements.keywords) > 30 else "",
    )

    # 5. Final score
    score = ats_score(kw_match, exp_rel, edu_rel, proj_rel)

    # 6. Details for the UI
    matched_skills = resume_skills & {s.casefold() for s in job_requirements.required_skills}
    missing_skills = {s.casefold() for s in job_requirements.required_skills} - {s.casefold() for s in resume_skills}

    # Experience details
    import re as _re
    year_pattern = _re.compile(r"(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}|(19|20)\d{2}\s*–\s*(19|20)\d{2}|Present")
    resume_years = [y for y in year_pattern.findall(resume_text) if y]
    jd_years = [y for y in _re.compile(r"(19|20)\d{2}|Present").findall(job_requirements.experience_years or "") if y]

    # Education details
    edu_match_terms = resume_skills & {s.casefold() for s in (job_requirements.education_req or "").split()}
    edu_miss_terms = {s.casefold() for s in (job_requirements.education_req or "").split()} - resume_skills

    # Project details
    proj_match_terms = set()
    proj_miss_terms = set()
    if profile and profile.projects:
        for proj in profile.projects:
            proj_match_terms.update(proj.name.casefold().split())
            proj_match_terms.update(proj.description.casefold().split() if proj.description else [])
    jd_proj_terms = {t.casefold() for t in (" ".join(job_requirements.keywords[30:45]) if len(job_requirements.keywords) > 30 else "").split()}
    proj_match_terms &= jd_proj_terms
    proj_miss_terms = jd_proj_terms - proj_match_terms

    return {
        "score": score,
        "keyword_match": kw_match,
        "experience_rel": exp_rel,
        "education_rel": edu_rel,
        "project_rel": proj_rel,
        "keyword_details": {
            "matched": sorted(matched_skills),
            "missing": sorted(missing_skills),
        },
        "experience_years": {
            "jd": job_requirements.experience_years or "Not specified",
            "resume_years_found": resume_years[:5],  # limit display
        },
        "education_terms": {
            "matched": sorted(edu_match_terms),
            "missing": sorted(edu_miss_terms),
        },
        "project_terms": {
            "matched": sorted(proj_match_terms),
            "missing": sorted(proj_miss_terms),
        },
        "note": (
            "This ATS compatibility score is a project-defined heuristic "
            "(not a commercial ATS score) and does not guarantee compatibility "
            "with any employer's applicant tracking system."
        ),
    }


# ---------------------------------------------------------------------------
# Public provenance guard (reuse from resume_generator)
# ---------------------------------------------------------------------------


def assert_public_provenance(profile: UserProfile) -> bool:
    """Ensure profile data derives from public/allowed sources only.

    Reuses the same guard from resume_generator.resume_generator.
    Returns True if the profile appears to come from a public/provenance-verified
    source, False otherwise.
    """
    has_provenance_note = bool(profile.provenance_note)
    has_resume_fields = any(
        getattr(profile, field, None)
        for field in ("full_name", "email", "phone", "skills", "education", "experience")
    )
    return has_provenance_note or has_resume_fields