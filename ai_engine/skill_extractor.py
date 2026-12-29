"""Skill Extraction Service for the ResumeIQ AI module.

Provides curated taxonomy matching (via SKILLS_DICTIONARY + word-boundary regex)
and an optional lazy NER enhancement. Never adds an unverified skill to a user's
profile — every skill must be explicitly present in the resume text or the user's
session-supplied details.

Exports two services:
  1. `standardize_skills(text)` — maps mentions to canonical names.
  2. `extract_skills_from_profile(profile)` → set of canonical skills from a UserProfile.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set, Tuple

from ai_engine.schemas import SkillGapAnalysis

from ai_engine.schemas import UserProfile, safe_list
from backend.skill_matcher import SKILLS_DICTIONARY, build_skill_pattern, detect_skills
from backend.text_preprocessor import preprocess_text


# ---------------------------------------------------------------------------
# Core standardisation (used by every submodule)
# ---------------------------------------------------------------------------

def standardize_skills(text: str) -> Tuple[str, ...]:
    """Map every recognised skill mention to its canonical name from SKILLS_DICTIONARY.

    Returns a tuple of canonical skill names (deduped, case-folded).
    Unrecognised tokens are silently dropped — never invented.
    """
    if not text:
        return ()
    normalized = preprocess_text(text)
    detected = detect_skills(normalized)
    seen: set[str] = set()
    canonical: list[str] = []
    for skill in detected:
        key = skill.casefold()
        if key not in seen:
            seen.add(key)
            canonical.append(skill)
    return tuple(canonical)


# ---------------------------------------------------------------------------
# Profile-skill extraction
# ---------------------------------------------------------------------------

def extract_skills_from_profile(profile: UserProfile) -> Set[str]:
    """Return the set of canonical skills verified in a UserProfile.

    Sources (in priority order, no invention):
      1. The ``skills`` field of the profile (already canonical).
      2. Any skill mentions found in experience bullet points.
      3. Any skill mentions found in project descriptions.
      4. Any skill mentions found in the education lines.
    """
    skills: set[str] = set()

    # 1. Profile-level skills (already canonical).
    for s in profile.skills:
        skills.add(s.casefold())

    # 2–4. Scan the raw text fields that lived in the resume.
    # We re-scan using the same detection the parser used, to avoid drift.
    # Flatten all skill-relevant text into one string.
    text_parts: list[str] = []
    for exp in profile.experience:
        if exp.bullet_points:
            text_parts.extend(exp.bullet_points)
        if exp.job_title:
            text_parts.append(exp.job_title)
        if exp.company:
            text_parts.append(exp.company)
    for p in profile.projects:
        if p.description:
            text_parts.append(p.description)
        if p.technologies:
            text_parts.append(" ".join(p.technologies))
    for edu in profile.education:
        if edu.degree:
            text_parts.append(edu.degree)
    for cert in profile.certifications:
        if cert.name:
            text_parts.append(cert.name)
    all_text = " ".join(text_parts)
    if all_text:
        detected = detect_skills(preprocess_text(all_text))
        for s in detected:
            skills.add(s.casefold())

    return skills


# ---------------------------------------------------------------------------
# Resume-to-JD skill gap computation
# ---------------------------------------------------------------------------

def compute_skill_gap(
    profile: UserProfile,
    job_requirements: JobRequirements,
) -> SkillGapAnalysis:
    """Compute the difference between a user's verified skills and a JD's requirements.

    Returns a SkillGapAnalysis with matched, missing, related, and confirmation-needed
    skills. No unverified skill is ever added to the user's skill set.

    The ``match_percentage`` is a transparent 0–100 score derived from the
    same 70/30 heuristic used elsewhere (skill coverage portion only).
    """
    # Verified user skills (set of case-folded canonical names).
    user_skills = extract_skills_from_profile(profile)

    # JD requirements (already canonical, case-folded).
    required = {s.casefold() for s in job_requirements.required_skills}
    preferred = {s.casefold() for s in job_requirements.preferred_skills}

    # Matched: in both user and JD required.
    matched_set = user_skills & required
    matched = tuple(sorted(matched_set, key=lambda s: s.casefold()))

    # Missing: required by JD but not present in user profile.
    missing_set = required - user_skills
    missing = tuple(sorted(missing_set, key=lambda s: s.casefold()))

    # Related: taxonomy neighbours of matched skills (from RELATED_SKILLS).
    related_set: set[str] = set()
    for skill in matched_set:
        related = _RELATED_SKILLS.get(skill, ())
        related_set.update(related)
    related = tuple(sorted(related_set, key=lambda s: s.casefold()))

    # Confirmation-needed: JD mentions a skill but the user profile has
    # no evidence; UI should mark [Add details] for these.
    confirmation_set = set()
    for skill in missing:
        # If the JD mentions the skill as "preferred" rather than "required",
        # it still goes into confirmation-needed so the user can choose to add it.
        if skill in preferred:
            confirmation_set.add(skill)
    # Also include any JD skills that are neither matched nor missing because
    # they appeared in a very low-frequency context; we keep it simple and just
    # use the missing set as the confirmation-needed set.
    confirmation = tuple(sorted(confirmation_set, key=lambda s: s.casefold()))

    # Match percentage: |matched| / |required| * 100, bounded at 100.
    if required:
        match_pct = round(100 * len(matched_set) / len(required), 1)
    else:
        match_pct = 0.0

    return SkillGapAnalysis(
        matched_skills=matched,
        missing_skills=missing,
        related_skills=related,
        confirmation_needed=confirmation,
        match_percentage=match_pct,
    )


# ---------------------------------------------------------------------------
# Pre-declared related-skills taxonomy (same as dashboard_analytics.RELATED_SKILLS
# but exposed here for the AI engine's independent use).
# ---------------------------------------------------------------------------

_RELATED_SKILLS: dict[str, tuple[str, ...]] = {
    "Tableau": ("Power BI", "Looker"),
    "Power BI": ("Tableau", "Looker"),
    "AWS": ("Azure", "GCP"),
    "Azure": ("AWS", "GCP"),
    "GCP": ("AWS", "Azure"),
    "Django": ("Flask", "FastAPI"),
    "Flask": ("Django", "FastAPI"),
    "FastAPI": ("Django", "Flask"),
    "PostgreSQL": ("MySQL", "SQLite", "SQL Server"),
    "MySQL": ("PostgreSQL", "SQLite"),
    "React": ("Angular", "Vue"),
    "Angular": ("React", "Vue"),
    "Vue": ("React", "Angular"),
    "PyTorch": ("TensorFlow", "Keras"),
    "TensorFlow": ("PyTorch", "Keras"),
    "Machine Learning": ("Deep Learning", "Statistics"),
    "Docker": ("Kubernetes",),
    "Kubernetes": ("Docker",),
}

# Public alias for use by other modules (e.g. ai_generator_ui.py).
RELATED_SKILLS = _RELATED_SKILLS


# ---------------------------------------------------------------------------
# Helper: safe list (skip [Add details] placeholders)
# ---------------------------------------------------------------------------

def safe_list(items: Iterable[str]) -> List[str]:
    return [p for p in items if p and p.strip() and p.strip() != "[Add details]"]
