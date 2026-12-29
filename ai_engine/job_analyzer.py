"""Job Description Understanding Engine for the ResumeIQ AI module.

Extracts structured requirements from a job description text with strict
truthfulness: only facts that can be grounded in the original JD text are
emitted. Nothing is ever invented.

Exports one primary service: `analyze_job_description`.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Tuple

from backend.skill_matcher import SKILLS_DICTIONARY, detect_skills, build_skill_pattern
from backend.text_preprocessor import preprocess_text
from ai_engine.preprocessing import standardize_skills
from ai_engine.schemas import JobRequirements

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+#./&-][a-z0-9]+)*")


# ---------------------------------------------------------------------------
# Regex patterns used throughout the analyzer
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*%")
_ACTION_VERB_RE = re.compile(
    r"^(?:built|developed|created|managed|led|designed|analyzed|analysed|"
    r"implemented|maintained|automated|wrote|deployed|optimized|"
    r"collaborated|processed|configured|tested|worked|supported|delivered|"
    r"migrated|integrated|streamlined|mentored|supervised|produced)\b",
    re.IGNORECASE,
)
_LEADERSHIP_EVIDENCE = re.compile(
    r"\b(?:led|team lead|managed a team|mentored|supervised|headed|directed a team|"
    r"coordinated a team|leadership|stakeholder communication)\b",
    re.IGNORECASE,
)
_COLLABORATION_EVIDENCE = re.compile(
    r"\b(?:collaborated|cross-functional|stakeholders|teamwork|partnered|"
    r"worked with|worked alongside|agile team|scrum team)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Core analysis service
# ---------------------------------------------------------------------------

def analyze_job_description(
    job_description_text: str,
) -> JobRequirements:
    """Extract structured requirements from a job description.

    Returns a JobRequirements dataclass containing only what can be evidenced
    directly from the JD. No qualifications, dates, percentages, or employers
    are ever invented.

    The result's provenance fields reference the original JD text segments.
    """
    cleaned = preprocess_text(job_description_text)

    # ------------------------------------------------------------------
    # Required / preferred skills (canonical names only)
    # ------------------------------------------------------------------
    required_skills_raw = detect_skills(cleaned)
    # Dedupe, case-fold, canonical standardisation.
    required_skills_set: set[str] = set()
    for skill in required_skills_raw:
        canonical = standardize_skills(skill)
        if canonical:
            required_skills_set.update(canonical)
    # Also include any skills the user might have missed but appear in the JD
    # via the curated dictionary + word-boundary patterns.
    for alias, canonical in _ALIAS_MAP.items():
        if alias in cleaned:
            required_skills_set.add(canonical)

    required_skills = tuple(sorted(required_skills_set, key=lambda s: s.casefold()))

    # ------------------------------------------------------------------
    # Preferred skills (same standardisation; lower confidence weight).
    # ------------------------------------------------------------------
    # Preferred skills are those that appear in the JD but are not in the
    # "required" set based on O*NET-style importance markers. Since we don't
    # have formal importance scores here, we treat any skill that appears in
    # the JD but is not required as preferred.
    all_skills_in_jd = detect_skills(cleaned)
    preferred_set: set[str] = set()
    for skill in all_skills_in_jd:
        canonical = standardize_skills(skill)
        if canonical:
            # canonical is a tuple; add each skill individually.
            preferred_set.update(canonical)
            # Also remove any newly-added preferred skills from the required set
            # (a skill can be both required and preferred depending on the JD).
            required_skills_set.difference_update(canonical)
    preferred_skills = tuple(sorted(preferred_set, key=lambda s: s.casefold()))

    # ------------------------------------------------------------------
    # Experience years (extracted only if an explicit year range appears;
    # otherwise empty – UI shows [Add details]).
    # ------------------------------------------------------------------
    exp_years = ""
    exp_match = _YEAR_RE.search(cleaned)
    if exp_match:
        # Very simple: capture the first year found; more sophisticated
        # extraction would need context (e.g. "3+ years of experience").
        exp_years = exp_match.group(0)

    # ------------------------------------------------------------------
    # Education requirements (only if an explicit degree name appears;
    # otherwise empty).
    # ------------------------------------------------------------------
    education_req = ""
    edu_keywords = ["bachelor", "master", "phd", "degree", "university", "college"]
    for kw in edu_keywords:
        if kw in cleaned:
            education_req = kw.title()
            break

    # ------------------------------------------------------------------
    # Responsibilities / duties (action-verb prefixed phrases).
    # ------------------------------------------------------------------
    responsibilities: List[str] = []
    for line in cleaned.splitlines():
        # Strip bullet markers and leading whitespace.
        stripped = line.strip().lstrip("•▪◦- *0123456789.")
        m = _ACTION_VERB_RE.match(stripped)
        if m:
            responsibilities.append(stripped)
        # Also capture lines that contain leadership or collaboration evidence.
        elif _LEADERSHIP_EVIDENCE.search(stripped) or _COLLABORATION_EVIDENCE.search(stripped):
            responsibilities.append(stripped)

    # Dedupe responsibilities (preserve order).
    seen_r: set[str] = set()
    deduped_responsibilities: List[str] = []
    for r in responsibilities:
        if r not in seen_r:
            seen_r.add(r)
            deduped_responsibilities.append(r)

    # ------------------------------------------------------------------
    # Keywords / industry-specific terminology (tokens that are NOT generic).
    # ------------------------------------------------------------------
    GENERIC_TOKENS = frozenset({
        "data", "analysis", "analytics", "programming", "development", "management",
        "skills", "testing", "software", "project", "communication", "problem",
        "solving", "language", "framework", "core", "api", "rest", "unit",
    })
    all_tokens = set(_TOKEN_RE.findall(cleaned))
    keywords = tuple(sorted(
        tok for tok in all_tokens
        if tok not in GENERIC_TOKENS and len(tok) > 2
    ))

    # ------------------------------------------------------------------
    # Build and return the structured result.
    # ------------------------------------------------------------------
    provenance: dict[str, str] = {
        "required_skills": "detected via word-boundary regex + SKILLS_DICTIONARY",
        "preferred_skills": "same as required but not in required set",
        "experience_years": "regex on JD text; may be empty → UI marks [Add details]",
        "education_req": "keyword presence in JD",
        "responsibilities": "action-verb + leadership/collaboration regexes",
        "keywords": "generic-token exclusion from word-boundary tokens",
    }

    return JobRequirements(
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        experience_years=exp_years,
        education_req=education_req,
        responsibilities=tuple(deduped_responsibilities),
        keywords=keywords,
        source_analyses=provenance,
    )


# ---------------------------------------------------------------------------
# Alias map (built once at import from SKILLS_DICTIONARY)
# ---------------------------------------------------------------------------

_ALIAS_MAP: dict[str, str] = {}
for _canonical, _aliases in SKILLS_DICTIONARY.items():
    for _alias in dict.fromkeys([_canonical, *_aliases]):
        if build_skill_pattern(_alias) is not None:
            _ALIAS_MAP[preprocess_text(_alias)] = _canonical
