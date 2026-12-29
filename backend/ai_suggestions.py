"""Optional Gemini AI suggestions with a truthful rule-based fallback."""

from __future__ import annotations

import re

from config import GEMINI_DEFAULT_MODEL, GEMINI_MAX_CHARS, get_gemini_api_key, get_gemini_model


def rule_based_suggestions(
    *,
    matched_skills: list[str],
    missing_skills: list[str],
) -> list[str]:
    """Produce concise, job-specific suggestions without inventing qualifications."""
    suggestions: list[str] = []

    for skill in missing_skills[:4]:
        suggestions.append(
            f"Add relevant {skill} experience if you genuinely have it "
            "(for example, a project or work entry showing how you used it)."
        )

    if matched_skills:
        highlights = ", ".join(matched_skills[:3])
        suggestions.append(
            f"Highlight your {highlights} work with concrete, truthful outcomes "
            "near the top of your resume."
        )
    else:
        suggestions.append(
            "Add a clearly labeled Skills section listing the tools you have "
            "actually used so your relevant experience is easy to identify."
        )

    if not missing_skills and matched_skills:
        suggestions.append(
            "You already cover every recognized skill in this job description; "
            "strengthen your experience entries with measurable results from "
            "your own work."
        )

    suggestions.append(
        "Use the job description's exact terminology only where it accurately "
        "describes your real experience; never list skills you do not have."
    )
    return suggestions[:6]


def _gemini_suggestions(
    *,
    resume_text: str,
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
    api_key: str,
    model: str,
) -> list[str] | None:
    """Call Gemini; return None on any failure so callers can fall back safely."""
    try:
        from google import genai
    except ImportError:
        return None

    prompt = f"""You are a careful resume reviewer helping a job seeker improve their resume for one specific job.

STRICT RULES:
- Never invent qualifications, degrees, employers, job titles, dates, certifications, achievements, or work experience that are not explicitly in the resume.
- Only suggest adding a missing skill if the candidate genuinely has that experience; otherwise suggest a truthful way to build it.
- Give 3 to 5 short, job-specific, actionable suggestions, one per line, with no headings, numbering, or markdown.
- Base every suggestion only on the resume and job description below.

Matched skills: {", ".join(matched_skills) or "None"}
Missing skills: {", ".join(missing_skills) or "None"}

RESUME:
{resume_text[:GEMINI_MAX_CHARS]}

JOB DESCRIPTION:
{job_description[:GEMINI_MAX_CHARS]}
"""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model, contents=prompt)
        raw = (response.text or "").strip()
    except Exception:
        return None

    bullets = [
        re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        for line in raw.splitlines()
    ]
    cleaned = [line for line in bullets if line and not line.startswith("#")]
    return cleaned[:6] or None


def generate_suggestions(
    *,
    resume_text: str,
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[list[str], str]:
    """Return (suggestions, source) where source is 'Gemini' or 'Rule-based'.

    Works with no API key or when the Gemini API is unavailable by falling back
    to the rule-based suggestion engine.
    """
    key = (api_key if api_key is not None else get_gemini_api_key()).strip()
    chosen_model = (model or get_gemini_model() or GEMINI_DEFAULT_MODEL).strip()

    if key:
        ai_result = _gemini_suggestions(
            resume_text=resume_text,
            job_description=job_description,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            api_key=key,
            model=chosen_model,
        )
        if ai_result:
            return ai_result, "Gemini"

    return (
        rule_based_suggestions(
            matched_skills=matched_skills,
            missing_skills=missing_skills,
        ),
        "Rule-based",
    )
