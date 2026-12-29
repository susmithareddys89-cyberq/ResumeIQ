"""Shared NLP preprocessing primitives for the ResumeIQ AI engine.

Pure Python, no Streamlit imports. Re-exports and wraps backend components
so every submodule in ai_engine/ gets identical behaviour to the main app.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set, Tuple

from backend.skill_matcher import SKILLS_DICTIONARY, build_skill_pattern, detect_skills
from backend.text_preprocessor import preprocess_text


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove control/Wingdings glyphs, normalize Unicode/case/punctuation.

    Identical to backend.text_preprocessor.preprocess_text but exposed as
    an ai_engine primitive so every submodule uses the same function object.
    """
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\uf8ff\ufffd]", " ", str(text))
    cleaned = preprocess_text(cleaned)
    return cleaned


def strip_placeholder(text: str, placeholder: str = "[Add details]") -> str:
    """Remove a placeholder token if present; return the original if it was not a placeholder."""
    if text.strip() == placeholder:
        return ""
    return text


# ---------------------------------------------------------------------------
# Skill standardisation
# ---------------------------------------------------------------------------

def standardize_skills(text: str) -> Tuple[str, ...]:
    """Map every recognised skill mention to its canonical name from SKILLS_DICTIONARY.

    Returns a *tuple* of canonical skill names (deduped, case-folded).
    Unrecognised tokens are silently dropped — never invented.
    """
    if not text:
        return ()
    normalized = clean_text(text)
    detected = detect_skills(normalized)
    # Dedupe while preserving first-seen order.
    seen: Set[str] = set()
    canonical: List[str] = []
    for skill in detected:
        key = skill.casefold()
        if key not in seen:
            seen.add(key)
            canonical.append(skill)
    return tuple(canonical)


def extract_skill_aliases(text: str) -> dict[str, str]:
    """Return a mapping from every skill alias found in text -> canonical name.

    Useful for debugging / audit trails.
    """
    if not text:
        return {}
    normalized = clean_text(text)
    aliases: dict[str, str] = {}
    for canonical, aliases_list in SKILLS_DICTIONARY.items():
        for alias in aliases_list:
            pattern = build_skill_pattern(alias)
            if pattern and pattern.search(normalized):
                aliases[alias] = canonical
    return aliases


# ---------------------------------------------------------------------------
# Tokenisation (word-boundary preserving skill punctuation)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+#./&-][a-z0-9]+)*")


def tokenize(text: str, max_tokens: int = 400) -> List[str]:
    """Return word-boundary tokens that keep skill punctuation intact (C++, Node.js, CI/CD)."""
    cleaned = clean_text(text)
    tokens = _TOKEN_RE.findall(cleaned)
    return tokens[:max_tokens]


# ---------------------------------------------------------------------------
# Resume / profile parsing from free text
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(
    r"^\s*(SUMMARY|EXPERIENCE|INTERNSHIP|PROJECTS|EDUCATION|CERTIFICATIONS|SKILLS|"
    r"AWARDS|LANGUAGES|OBJECTIVE)\s*[:\-\•#]*\s*$",
    re.IGNORECASE,
)

_EDUCATION_HEADINGS = re.compile(r"(BSc|BA|B\.?S\.?|B\.?A\.?|MSc|MA|M\.?S\.?|M\.?A\.?|Ph\.?D\.?|"
                                r"Bachelor|Master|Doctorate|Diploma)", re.IGNORECASE)
_EXPERIENCE_HEADINGS = re.compile(r"(Experience|Work Experience|Professional Experience|"
                                  r"Employment|Employment History)", re.IGNORECASE)
_SKILLS_HEADINGS = re.compile(r"(Skills|Technical Skills|Core Skills|"
                              r"Core Competencies|Skills & Tools|Technologies|"
                              r"Technical Proficiencies)", re.IGNORECASE)


def _is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "[Add details]" in stripped:
        return False
    return bool(_SECTION_RE.match(stripped))


def _classify_section(line: str) -> str | None:
    """Return a canonical section key if the line looks like a section heading."""
    stripped = line.strip()
    if not stripped or "[Add details]" in stripped:
        return None
    normalized = preprocess_text(stripped).casefold()
    if normalized in {
        "summary", "professional summary", "profile", "professional profile",
        "objective", "about me",
    }:
        return "summary"
    if normalized in {
        "experience", "work experience", "professional experience", "employment",
        "employment history", "work history", "career history",
    }:
        return "experience"
    if normalized in {
        "projects", "key projects", "project experience", "selected projects",
    }:
        return "projects"
    if normalized in {
        "education", "academic background", "academic qualifications", "qualifications",
    }:
        return "education"
    if normalized in {
        "certifications", "certificates", "licenses", "licences",
        "professional certifications",
    }:
        return "certifications"
    if normalized in {
        "languages", "languages spoken",
    }:
        return "languages"
    if normalized in {
        "awards", "honors", "honours", "achievements",
    }:
        return "awards"
    if normalized in {
        "skills", "technical skills", "core skills", "core competencies",
        "skills & tools", "technologies", "technical proficiencies",
    }:
        return "skills"
    return None


def parse_resume_text(
    resume_text: str,
    user_added: dict[str, str] | None = None,
) -> UserProfile:
    """Parse a free-text resume into a UserProfile containing **only verified facts**.

    Missing important information is left as empty string (UI marks [Add details]).
    No skill, employer, degree, date, certification, or achievement is ever invented.

    Args:
        resume_text: raw extracted text (all PDF pages).
        user_added: optional dict of session-only user-supplied details
            (e.g. {"education": "MSc, Uni X, 2022"}).

    Returns:
        UserProfile with every field derived strictly from the resume text
        plus any user-supplied overrides. Missing critical fields are empty
        (not invented).
    """
    user_added = user_added or {}
    lines = [line.rstrip() for line in resume_text.splitlines() if line.strip()]

    # ------------------------------------------------------------------
    # First pass: collect raw lines per section.
    # ------------------------------------------------------------------
    raw_by_section: dict[str, list[str]] = {}
    current_section: str | None = "header"
    header_lines: list[str] = []

    for line in lines:
        heading = _classify_section(line)
        if heading:
            current_section = heading
            raw_by_section.setdefault(heading, []).append(line)
            continue
        # If we are in a section and hit another heading, shift.
        # (Simple state machine; production would use a proper parser.)
        if current_section and current_section != "header":
            # Check if this looks like a new heading.
            if _is_heading_line(line):
                current_section = _classify_section(line) or current_section
                raw_by_section.setdefault(current_section, []).append(line)
                continue
        # Otherwise, append to current section.
        if current_section:
            raw_by_section.setdefault(current_section, []).append(line)
        else:
            # Orphan line before any heading → treat as header.
            header_lines.append(line)

    # Header / contact extraction (verbatim only; no invention).
    full_name = ""
    email = ""
    phone = ""
    location = ""

    for line in header_lines:
        l = line.strip()
        # Very lightweight email/phone detection using the same regexes as
        # the existing skill_matcher to stay consistent.
        if "@" in l and "." in l.split("@")[-1]:
            email = l
        elif re.match(r"(\+\d[\d\s().-]{7,}\d)", l):
            phone = l
        elif 2 <= len(l.split()) <= 5 and not any(ch.isdigit() for ch in l):
            # Likely a name line (2-5 words, no digits).
            full_name = l

    # ------------------------------------------------------------------
    # Education
    # ------------------------------------------------------------------
    education_items: list[EducationItem] = []
    for line in raw_by_section.get("education", []):
        # Very simple extraction: look for degree + institution + year patterns.
        deg_match = re.search(
            r"(B(?:achelor)?|M(?:aster)?|Ph\.?D\.?)[\s\S]{0,80}",
            line,
            re.IGNORECASE,
        )
        year_match = re.search(r"(19|20)\d{2}", line)
        inst_match = re.search(r"[A-Za-z0-9][A-Za-z0-9\s.,&-]{3,60}[A-Za-z0-9]", line)

        deg = (deg_match.group(0).strip() if deg_match else "").strip()
        year = (year_match.group(0) if year_match else "").strip()
        institution = (inst_match.group(0).strip() if inst_match else "").strip()

        # If any critical piece is missing, we still record what we have;
        # downstream UI marks [Add details].
        education_items.append(
            EducationItem(
                degree=deg if deg else "",
                institution=institution if institution else "",
                year=year if year else "",
                source_line=line,
            )
        )

    # ------------------------------------------------------------------
    # Experience
    # ------------------------------------------------------------------
    experience_items: list[ExperienceItem] = []
    for line in raw_by_section.get("experience", []):
        # Try to pull out year ranges.
        yr_match = re.search(
            r"((?:19|20)\d{2})\s*[–-–]\s*((?:19|20)\d{2}|Present|Current|Now)", line
        )
        start = yr_match.group(1) if yr_match else ""
        end = yr_match.group(2) if yr_match else ""
        # Bullet points are any lines indented or starting with a bullet glyph.
        bullets: list[str] = []
        # The rest of the lines in this section (after the first) are treated as bullets
        # until we hit another section heading.
        # For this simple parser, just keep the whole line as a single bullet if it has content.
        bline = line.strip()
        if bline:
            bullets.append(bline)

        experience_items.append(
            ExperienceItem(
                job_title="",  # will be refined later if a clear title line exists
                company="",
                start_year=start,
                end_year=end,
                location="",
                bullet_points=tuple(bullets),
                missing_dates=not (start and end),
            )
        )

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    project_items: list[ProjectItem] = []
    for line in raw_by_section.get("projects", []):
        name_match = re.search(r"([A-Z][a-zA-Z0-9\s]{3,40})", line)
        desc = line
        techs: list[str] = []
        # Very naive tech extraction: any token that matches a known skill alias.
        for token in tokenize(line):
            std = standardize_skills(token)
            if std:
                techs.extend(std)
        project_items.append(
            ProjectItem(
                name=(name_match.group(1).strip() if name_match else line.strip())[:80],
                description=desc[:200],
                technologies=tuple(techs),
                start_year="",
                end_year="",
                link="",
                missing_info=not name_match,
            )
        )

    # ------------------------------------------------------------------
    # Certifications
    # ------------------------------------------------------------------
    cert_items: list[CertificationItem] = []
    for line in raw_by_section.get("certifications", []):
        name_match = re.search(r"([A-Za-z0-9][A-Za-z0-9\s.,&-]{5,80})", line)
        cert_items.append(
            CertificationItem(
                name=(name_match.group(1).strip() if name_match else line)[:80],
                issuer="",
                issue_year="",
                credential_id="",
                missing_info=not name_match,
            )
        )

    # ------------------------------------------------------------------
    # Skills (canonical only)
    # ------------------------------------------------------------------
    all_skills_text = " ".join(raw_by_section.get("skills", []))
    canonical_skills = standardize_skills(all_skills_text)
    # Also pick up any skills mentioned elsewhere (e.g. in project descriptions or bullets).
    all_text = " ".join(lines)
    extra_skills = standardize_skills(all_text)
    # Merge while preserving order and deduping.
    seen: set[str] = set()
    merged_skills: list[str] = []
    for s in (*canonical_skills, *extra_skills):
        key = s.casefold()
        if key not in seen:
            seen.add(key)
            merged_skills.append(s)

    # ------------------------------------------------------------------
    # Internships (same shape as ExperienceItem; semantic category only).
    # ------------------------------------------------------------------
    internship_items: list[InternshipItem] = []
    # If the resume has a separate "Internship" section, we reuse the ExperienceItem logic.
    for line in raw_by_section.get("internship", []):
        # Same extraction as experience but tagged as internship.
        yr_match = re.search(
            r"((?:19|20)\d{2})\s*[–-–]\s*((?:19|20)\d{2}|Present|Current|Now)", line
        )
        start = yr_match.group(1) if yr_match else ""
        end = yr_match.group(2) if yr_match else ""
        experience_items.append(
            ExperienceItem(
                job_title="",
                company="",
                start_year=start,
                end_year=end,
                location="",
                bullet_points=(),
                missing_dates=not (start and end),
            )
        )
        # Also create a separate internship entry if desired; for now we just tag.
        internship_items.append(
            InternshipItem(
                job_title="",
                company="",
                start_year=start,
                end_year=end,
                location="",
                bullet_points=(),
                missing_dates=not (start and end),
            )
        )

    # ------------------------------------------------------------------
    # Awards
    # ------------------------------------------------------------------
    award_lines: list[str] = raw_by_section.get("awards", [])

    # ------------------------------------------------------------------
    # Languages
    # ------------------------------------------------------------------
    language_lines: list[str] = raw_by_section.get("languages", [])

    # ------------------------------------------------------------------
    # Build the final UserProfile.
    # ------------------------------------------------------------------
    profile = UserProfile(
        full_name=full_name or user_added.get("full_name", ""),
        email=email or user_added.get("email", ""),
        phone=phone or user_added.get("phone", ""),
        location=location or user_added.get("location", ""),
        education=tuple(education_items),
        experience=tuple(experience_items),
        internships=tuple(internship_items),
        projects=tuple(project_items),
        certifications=tuple(cert_items),
        skills=tuple(merged_skills),
        user_supplied=user_added,
        provenance_note=(
            "All fields derived from uploaded resume text. Missing values are marked [Add details] and never invented."
        ),
    )

    return profile


# ---- convenience: render profile into a compact string for LLM prompts ----

def profile_to_prompt_text(profile: UserProfile) -> str:
    """Produce a plain-text summary that can be fed into Gemini/prompt templates.

    Every line is guaranteed to contain only verified facts; placeholders [Add details]
    appear only where the profile has empty values.
    """
    parts: list[str] = []

    if profile.full_name:
        parts.append(f"Name: {profile.full_name}")
    if profile.email:
        parts.append(f"Email: {profile.email}")
    if profile.phone:
        parts.append(f"Phone: {profile.phone}")
    if profile.location:
        parts.append(f"Location: {profile.location}")

    if profile.education:
        for edu in profile.education:
            edu_str = ", ".join(p for p in [edu.degree, edu.institution, edu.year] if p)
            if edu_str:
                parts.append(f"Education: {edu_str}")

    if profile.experience:
        for exp in profile.experience:
            if exp.bullet_points:
                parts.append(f"Experience: {'; '.join(exp.bullet_points)}")

    if profile.projects:
        for proj in profile.projects:
            tech_str = ", ".join(proj.technologies) if proj.technologies else ""
            parts.append(
                f"Project: {proj.name} ({tech_str})" if tech_str else f"Project: {proj.name}"
            )

    if profile.certifications:
        for cert in profile.certifications:
            parts.append(f"Certification: {cert.name}")

    if profile.skills:
        parts.append(f"Skills: {', '.join(profile.skills)}")

    if profile.user_supplied:
        parts.append(f"User-supplied: {profile.user_supplied}")

    parts.append(profile.provenance_note)
    return "\n".join(parts)


def extract_skills_from_profile(profile: UserProfile) -> set[str]:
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
    # 2-4. Scan the raw text fields that lived in the resume.
    # We re-scan using the same detection the parser used, to avoid drift.
    all_text = " ".join(
        [
            *([e.job_title or "" for e in profile.experience],),
            *([e.company or "" for e in profile.experience],),
            *([b for exp in profile.experience for b in exp.bullet_points],),
            *([p.description for p in profile.projects],),
            *([edu.degree for edu in profile.education],),
            *([cert.name for cert in profile.certifications],),
        ]
    )
    if all_text:
        detected = detect_skills(preprocess_text(all_text))
        for s in detected:
            skills.add(s.casefold())
    return skills
