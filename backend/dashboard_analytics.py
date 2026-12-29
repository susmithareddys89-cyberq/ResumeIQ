"""Data-driven dashboard indicators derived strictly from real analysis results.

No experience, metrics, leadership traits, or qualifications are invented here.
When the resume or PDF does not contain enough evidence, indicators return None
so the UI can display an honest "Not enough information" state.
"""

from __future__ import annotations

import re
from datetime import datetime

from backend.text_preprocessor import preprocess_text
from config import GEMINI_MAX_CHARS

# Related alternatives used only as an explicitly labeled "Partial Match"
# diagnostic. They are NOT counted as matched skills in the 70/30 score.
RELATED_SKILLS: dict[str, tuple[str, ...]] = {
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
    "Spark": ("Hadoop",),
}

GENERIC_TOKENS = frozenset({
    "data", "analysis", "analytics", "programming", "development", "management",
    "skills", "testing", "software", "project", "communication", "problem",
    "solving", "language", "framework", "core", "api", "rest", "unit",
})

STANDARD_FONTS = (
    "helvetica", "arial", "calibri", "times", "cambria", "georgia", "verdana",
    "tahoma", "garamond", "courier", "dejavu", "liberation", "roboto",
    "opensans", "open sans", "noto", "segoe", "sans", "serif",
)

_YEAR_RANGE = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|current|now)\b",
    re.IGNORECASE,
)
_BULLET_PREFIX = re.compile(r"^\s*(?:[•▪◦●\-*]|\d+[.)])\s*")
_ACTION_VERBS = re.compile(
    r"^(?:built|developed|created|managed|led|designed|analyzed|analysed|"
    r"implemented|maintained|automated|wrote|deployed|optimized|optimised|"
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


def extract_experience_timeline(
    raw_lines: list[str] | None = None,
    resume_text: str = "",
    max_entries: int = 8,
) -> list[dict]:
    """Derive employment year ranges and durations from actual resume text.

    Returns an empty list when no explicit year ranges are present.
    """
    lines = [line.strip() for line in (raw_lines or []) if line.strip()]
    if not lines and resume_text:
        lines = [line.strip() for line in resume_text.splitlines() if line.strip()]

    current_year = datetime.now().year
    seen: set[tuple[int, int, str]] = set()
    entries: list[dict] = []

    for index, line in enumerate(lines):
        for match in _YEAR_RANGE.finditer(line):
            start = int(match.group(1))
            end_token = match.group(2).lower()
            end = current_year if end_token in ("present", "current", "now") else int(end_token)
            if end < start or start < 1950 or end > current_year + 1:
                continue
            context_line = line if len(line) > 12 and index > 0 else ""
            if not context_line and index + 1 < len(lines):
                context_line = lines[index + 1]
            label = context_line[:90].strip() or "Date range found in resume"
            key = (start, end, label)
            if key in seen:
                continue
            seen.add(key)
            entries.append({
                "start": start,
                "end": end,
                "duration": end - start + 1,
                "label": label,
                "is_current": end_token in ("present", "current", "now"),
            })
        if len(entries) >= max_entries:
            break

    return sorted(entries, key=lambda item: (item["start"], item["end"]))


def calculate_signal_scores(
    resume_text: str,
    matched_skills: list[str],
    missing_skills: list[str],
) -> dict[str, dict]:
    """Return evidence-based Technical Skills, Leadership, and Collaboration signals.

    Each signal contains ``value`` (0-100 or None when evidence is insufficient),
    ``evidence`` (human explanation), and ``hits`` (count of supporting phrases).
    """
    required = len(matched_skills) + len(missing_skills)
    technical = (
        round((len(matched_skills) / required) * 100, 1)
        if required
        else None
    )
    leadership_hits = len(set(m.group(0).lower() for m in _LEADERSHIP_EVIDENCE.finditer(resume_text or "")))
    collaboration_hits = len(set(m.group(0).lower() for m in _COLLABORATION_EVIDENCE.finditer(resume_text or "")))

    return {
        "Technical Skills": {
            "value": technical,
            "hits": len(matched_skills),
            "evidence": (
                f"Derived from {len(matched_skills)} of {required} recognized job-description skills."
                if technical is not None
                else "Not enough information: no recognizable job skills detected."
            ),
        },
        "Leadership": {
            "value": min(100, leadership_hits * 35) if leadership_hits else None,
            "hits": leadership_hits,
            "evidence": (
                f"Based on {leadership_hits} explicit leadership phrase(s) in the resume "
                "(heuristic, not a validated assessment)."
                if leadership_hits
                else "Not enough information: no explicit leadership evidence found."
            ),
        },
        "Collaboration": {
            "value": min(100, collaboration_hits * 35) if collaboration_hits else None,
            "hits": collaboration_hits,
            "evidence": (
                f"Based on {collaboration_hits} explicit collaboration phrase(s) in the resume "
                "(heuristic, not a validated personality assessment)."
                if collaboration_hits
                else "Not enough information: no explicit collaboration evidence found."
            ),
        },
    }


def classify_skill_gaps(
    matched_skills: list[str],
    missing_skills: list[str],
    resume_text: str,
) -> list[dict]:
    """Assign each required skill to Matched / Partial Match / Keyword Gap / Missing.

    These diagnostic categories are separate from the official matched/missing
    lists and do not alter the 70/30 score.
    """
    normalized_resume = preprocess_text(resume_text)
    resume_tokens = set(normalized_resume.split())
    matched_set = set(matched_skills)
    rows: list[dict] = []

    for skill in sorted(set(matched_skills) | set(missing_skills), key=str.casefold):
        if skill in matched_set:
            rows.append({"skill": skill, "category": "Matched",
                         "note": "Exact skill detected in both resume and job description."})
            continue

        related = [alt for alt in RELATED_SKILLS.get(skill, ()) if alt in matched_set]
        if related:
            rows.append({
                "skill": skill,
                "category": "Partial Match",
                "note": f"Related alternative found in resume: {', '.join(related)} (not an exact match).",
            })
            continue

        tokens = [
            token for token in preprocess_text(skill).split()
            if len(token) > 2 and token not in GENERIC_TOKENS
        ]
        overlaps = [token for token in tokens if token in resume_tokens]
        if overlaps:
            rows.append({
                "skill": skill,
                "category": "Keyword Gap",
                "note": f"Partial wording overlap in resume: {', '.join(overlaps)}; exact skill not found.",
            })
        else:
            rows.append({
                "skill": skill,
                "category": "Missing",
                "note": "No evidence of this exact skill or its wording found in the resume.",
            })
    return rows


HEATMAP_CATEGORIES = ("Matched", "Partial Match", "Keyword Gap", "Missing")


def build_heatmap_matrix(gap_rows: list[dict]) -> tuple[list[str], list[str], list[list[int]], list[list[str]]]:
    """Return (categories, skills, 0/1 matrix, hover notes) for a Plotly heatmap."""
    skills = [row["skill"] for row in gap_rows]
    matrix = [
        [1 if row["category"] == category else 0 for row in gap_rows]
        for category in HEATMAP_CATEGORIES
    ]
    notes = [
        [row["note"] if row["category"] == category else "—" for row in gap_rows]
        for category in HEATMAP_CATEGORIES
    ]
    return list(HEATMAP_CATEGORIES), skills, matrix, notes


def extract_resume_bullets(raw_lines: list[str] | None, resume_text: str = "", limit: int = 12) -> list[str]:
    """Select real resume lines that look like experience bullets or statements."""
    lines = [line.strip() for line in (raw_lines or []) if line.strip()]
    if not lines and resume_text:
        lines = [line.strip() for line in resume_text.splitlines() if line.strip()]

    bullets: list[str] = []
    for line in lines:
        cleaned = _BULLET_PREFIX.sub("", line).strip()
        if not (25 <= len(cleaned) <= 280):
            continue
        if _BULLET_PREFIX.match(line) or _ACTION_VERBS.match(cleaned):
            if cleaned not in bullets:
                bullets.append(cleaned)
        if len(bullets) >= limit:
            break

    if not bullets:
        for line in lines[1:]:
            if 40 <= len(line) <= 280 and line not in bullets:
                bullets.append(line)
            if len(bullets) >= min(5, limit):
                break
    return bullets


def rule_based_bullet_revision(
    bullet: str,
    matched_skills: list[str],
    missing_skills: list[str],
) -> str:
    """Propose a truthful revision without adding any new facts or metrics."""
    lower = bullet.lower()
    found = [skill for skill in matched_skills if skill.lower() in lower]
    if re.search(r"\d", bullet):
        base = "This bullet already includes a verifiable figure; make sure it reflects your own measured result."
    else:
        base = (
            "Add the real scope or outcome you personally delivered (for example, who used it "
            "or what decision it supported), only where you can verify it."
        )
    if found:
        base = f"Keep the verified {', '.join(found[:2])} work and " + base[0].lower() + base[1:]
    related_missing = [
        skill for skill in missing_skills[:3]
        if any(token in lower for token in preprocess_text(skill).split() if len(token) > 3)
    ]
    if related_missing:
        base += f" If you genuinely used {related_missing[0]}, name it explicitly; otherwise leave it out."
    return base


def _gemini_bullet_revisions(
    bullets: list[str],
    resume_text: str,
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
    api_key: str,
    model: str,
) -> list[str] | None:
    """Ask Gemini to suggest truthful revisions; return None on any failure."""
    try:
        from google import genai
    except ImportError:
        return None

    numbered = "\n".join(f"{i}. {b}" for i, b in enumerate(bullets, 1))
    prompt = f"""You are a strict, truthful resume editor.

STRICT RULES:
- Rewrite each numbered bullet to better reflect the job description WITHOUT adding any new facts, numbers, metrics, tools, employers, degrees, or achievements.
- Never claim the candidate has a skill that is not listed under matched skills.
- If a bullet lacks a measurable outcome, add a bracketed reminder like [add your real, verifiable outcome] instead of inventing one.
- Return exactly {len(bullets)} lines, one suggested revision per line, in the same order, with no numbering or markdown.

Matched skills: {', '.join(matched_skills) or 'None'}
Missing skills: {', '.join(missing_skills) or 'None'}

JOB DESCRIPTION:
{job_description[:GEMINI_MAX_CHARS]}

RESUME:
{resume_text[:GEMINI_MAX_CHARS]}

ORIGINAL BULLETS:
{numbered}
"""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model, contents=prompt)
        lines = [line.strip() for line in (response.text or "").splitlines() if line.strip()]
        lines = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line) for line in lines]
        if len(lines) == len(bullets):
            return lines
    except Exception:
        return None
    return None


def build_bullet_feedback(
    *,
    raw_lines: list[str] | None,
    resume_text: str,
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """Build original-vs-suggested bullet panels plus quantifiable-achievement note."""
    bullets = extract_resume_bullets(raw_lines, resume_text)
    if not bullets:
        return {
            "items": [],
            "quantifiable_note": "Not enough resume bullet text detected to review achievements.",
            "source": "Rule-based",
        }

    revised = None
    source = "Rule-based"
    if api_key:
        from config import GEMINI_DEFAULT_MODEL, get_gemini_model

        revised = _gemini_bullet_revisions(
            bullets=bullets,
            resume_text=resume_text,
            job_description=job_description,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            api_key=api_key,
            model=model or get_gemini_model() or GEMINI_DEFAULT_MODEL,
        )
        if revised:
            source = "Gemini"

    if not revised:
        revised = [
            rule_based_bullet_revision(bullet, matched_skills, missing_skills)
            for bullet in bullets
        ]

    quantified = sum(1 for bullet in bullets if re.search(r"\d", bullet))
    if quantified:
        quant_note = (
            f"{quantified} of {len(bullets)} extracted bullet(s) contain a figure. "
            "Verify every number against your real work before submitting."
        )
    else:
        quant_note = (
            "No quantifiable achievements were detected in the extracted bullets. "
            "Add real, verifiable numbers only where you can support them."
        )

    return {
        "items": [
            {"original": original, "suggested": suggestion}
            for original, suggestion in zip(bullets, revised)
        ],
        "quantifiable_note": quant_note,
        "source": source,
    }


def evaluate_ats_checks(
    diagnostics: dict | None,
    skill_coverage: float | None,
) -> list[dict]:
    """Return four real status checks with icons, progress, and descriptions."""
    checks: list[dict] = []

    # 1. Font Check (real embedded font metadata when PDF is available).
    fonts = (diagnostics or {}).get("fonts") or []
    if fonts:
        unusual = [f for f in fonts if not any(name in f.lower() for name in STANDARD_FONTS)]
        if len(fonts) <= 3 and not unusual:
            checks.append({
                "icon": "✅", "name": "Font Check", "status": "pass", "progress": 100,
                "description": f"{len(fonts)} standard font(s) detected: {', '.join(fonts[:3])}.",
            })
        else:
            checks.append({
                "icon": "⚠️", "name": "Font Check", "status": "warning", "progress": 60,
                "description": (
                    f"{len(fonts)} font(s) detected ({', '.join(fonts[:4])}); "
                    "uncommon or many fonts can affect some parsers."
                ),
            })
    else:
        checks.append({
            "icon": "⚠️", "name": "Font Check", "status": "warning", "progress": 0,
            "description": "Font metadata unavailable for this saved record; re-upload the PDF to run this check.",
        })

    # 2. Header Parsing (contact details in top lines).
    if diagnostics:
        if diagnostics.get("has_contact_header"):
            checks.append({
                "icon": "✅", "name": "Header Parsing", "status": "pass", "progress": 100,
                "description": "Email, phone, or profile link found in the top lines of the resume.",
            })
        else:
            checks.append({
                "icon": "⚠️", "name": "Header Parsing", "status": "warning", "progress": 45,
                "description": "No email, phone, or profile link found in the top lines of the PDF.",
            })
    else:
        checks.append({
            "icon": "⚠️", "name": "Header Parsing", "status": "warning", "progress": 0,
            "description": "PDF header unavailable for this saved record; re-upload the PDF to run this check.",
        })

    # 3. Table Detection (real pdfplumber table detection).
    if diagnostics:
        tables = int(diagnostics.get("table_count", 0))
        if tables == 0:
            checks.append({
                "icon": "✅", "name": "Table Detection", "status": "pass", "progress": 100,
                "description": "No layout tables detected in the uploaded PDF.",
            })
        else:
            checks.append({
                "icon": "⚠️", "name": "Table Detection", "status": "warning", "progress": 55,
                "description": f"{tables} table(s) detected; some text parsers may read columns out of order.",
            })
    else:
        checks.append({
            "icon": "⚠️", "name": "Table Detection", "status": "warning", "progress": 0,
            "description": "Table metadata unavailable for this saved record; re-upload the PDF to run this check.",
        })

    # 4. Keyword Coverage (real recognized skill coverage).
    if skill_coverage is None:
        checks.append({
            "icon": "⚠️", "name": "Keyword Coverage", "status": "warning", "progress": 0,
            "description": "No recognizable skills found in the job description, so coverage is N/A.",
        })
    elif skill_coverage >= 70:
        checks.append({
            "icon": "✅", "name": "Keyword Coverage", "status": "pass", "progress": round(skill_coverage, 1),
            "description": f"{skill_coverage:.1f}% of recognized job-description skills found in the resume.",
        })
    elif skill_coverage >= 40:
        checks.append({
            "icon": "⚠️", "name": "Keyword Coverage", "status": "warning", "progress": round(skill_coverage, 1),
            "description": f"{skill_coverage:.1f}% of recognized job-description skills found in the resume.",
        })
    else:
        checks.append({
            "icon": "❌", "name": "Keyword Coverage", "status": "fail", "progress": round(skill_coverage, 1),
            "description": f"{skill_coverage:.1f}% of recognized job-description skills found in the resume.",
        })

    return checks


def build_share_summary(current: dict) -> str:
    """Build an honest, shareable text summary from real analysis values."""
    score = current.get("final_score")
    coverage = current.get("skill_coverage")
    lines = [
        f"ResumeIQ Analysis Summary - {current.get('resume_filename', 'Resume')}",
        f"Match Score: {'Not calculable' if score is None else f'{int(round(score))}/100'}",
        f"Skill Coverage (70% weight): {'N/A' if coverage is None else f'{coverage:.1f}%'}",
        f"TF-IDF Text Similarity (30% weight): {current.get('text_similarity', 0):.1f}%",
        f"Matched Skills: {', '.join(current.get('matched_skills', [])) or 'None'}",
        f"Missing Skills: {', '.join(current.get('missing_skills', [])) or 'None'}",
        "Heuristic project score; not a commercial ATS score or hiring prediction.",
    ]
    return "\n".join(lines)
