"""Optional, truthful tailored-resume draft builder.

All facts come only from the selected lines of the uploaded resume and optional
details typed by the user in the current session. Nothing here is persisted to
the database, and no skills, experience, education, achievements, dates, or
certifications are ever invented.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from backend.skill_matcher import SKILLS_DICTIONARY
from config import GEMINI_DEFAULT_MODEL, GEMINI_MAX_CHARS, get_gemini_api_key, get_gemini_model

PLACEHOLDER = "[Add details]"
DRAFT_NOTICE = (
    "This is an editable draft, not a finished resume. Review every line before "
    "downloading or submitting it. ResumeIQ never invents skills, work experience, "
    "education, achievements, dates, or certifications; any missing important "
    "information is marked with [Add details]."
)

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "profile", "professional profile", "objective", "about me"),
    "experience": ("experience", "work experience", "professional experience", "employment", "employment history", "work history", "career history"),
    "skills": ("skills", "technical skills", "core skills", "core competencies", "skills & tools", "technologies", "technical proficiencies"),
    "education": ("education", "academic background", "academic qualifications", "qualifications"),
    "projects": ("projects", "key projects", "project experience", "selected projects"),
    "certifications": ("certifications", "certificates", "licenses", "licences", "professional certifications"),
    "languages": ("languages",),
    "awards": ("awards", "honors", "honours", "achievements"),
}

SECTION_TITLES: dict[str, str] = {
    "header": "",
    "summary": "Professional Summary",
    "skills": "Skills",
    "experience": "Experience",
    "projects": "Projects",
    "education": "Education",
    "certifications": "Certifications",
    "languages": "Languages",
    "awards": "Awards & Achievements",
    "additional": "Additional Details",
}

DEFAULT_ORDER = (
    "header", "summary", "skills", "experience", "projects",
    "education", "certifications", "languages", "awards", "additional",
)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_LINK = re.compile(r"(?:linkedin|github|portfolio|https?://|www\.)[^\s|]*", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s*%")
_BULLET = re.compile(r"^\s*(?:[•▪◦●\-*]|\d+[.)])\s*")

JD_EMPHASIS = {
    "experience": ("experience", "years", "employment", "worked", "role", "responsibilities"),
    "skills": ("skills", "technical", "tools", "proficient", "frameworks", "languages", "stack"),
    "education": ("degree", "bachelor", "master", "education", "university", "college", "phd"),
    "projects": ("projects", "portfolio", "built", "shipped", "case study"),
}


@dataclass
class ResumeDetail:
    """One verbatim line from the uploaded resume, labeled by section."""

    id: str
    section: str
    label: str
    text: str


def _heading_key(line: str) -> str | None:
    """Return the canonical section key if a line looks like a section heading."""
    stripped = line.strip().strip(":_-*#• ")
    if not stripped or len(stripped) > 55 or "@" in stripped or _LINK.search(stripped):
        return None
    normalized = re.sub(r"\s+", " ", stripped).casefold()
    for key, aliases in SECTION_ALIASES.items():
        if normalized in aliases or normalized.startswith(aliases[0] + " "):
            return key
    return None


def parse_resume_details(
    raw_lines: list[str] | None = None,
    resume_text: str = "",
) -> list[ResumeDetail]:
    """Split real resume lines into selectable, verbatim detail entries."""
    lines = [line.strip() for line in (raw_lines or []) if line.strip()]
    if not lines and resume_text:
        lines = [line.strip() for line in resume_text.splitlines() if line.strip()]

    details: list[ResumeDetail] = []
    section = "header"
    counter = 0
    for raw in lines:
        # pdfplumber renders some PDF bullet glyphs as (cid:127); normalize display only.
        line = raw.replace("(cid:127)", "•").strip()
        if not line:
            continue
        heading = _heading_key(line)
        if heading:
            section = heading
            continue
        counter += 1
        details.append(ResumeDetail(
            id=f"detail_{counter}",
            section=section,
            label=f"[{SECTION_TITLES.get(section, 'Header')}] {line[:78]}",
            text=line,
        ))
    return details


def extract_contact_fields(details: list[ResumeDetail]) -> dict[str, str]:
    """Extract only contact strings literally present in the resume header."""
    header_text = "\n".join(d.text for d in details if d.section == "header")
    email_match = _EMAIL.search(header_text)
    phone_match = _PHONE.search(header_text)
    link_match = _LINK.search(header_text)

    name = ""
    for line in header_text.splitlines():
        cleaned = line.strip()
        if not cleaned or _BULLET.match(cleaned) or _heading_key(cleaned):
            continue
        # Strip contact tokens while preserving the name portion of a combined header line.
        candidate = _EMAIL.sub("", cleaned)
        candidate = _PHONE.sub("", candidate)
        candidate = _LINK.sub("", candidate)
        candidate = re.sub(r"[|•\t]+", " ", candidate)
        candidate = re.sub(r"\s{2,}", " ", candidate).strip(" -–—,:")
        if 2 <= len(candidate.split()) <= 5 and not any(ch.isdigit() for ch in candidate):
            name = candidate
            break

    return {
        "name": name,
        "email": email_match.group(0) if email_match else "",
        "phone": phone_match.group(0).strip() if phone_match else "",
        "links": link_match.group(0) if link_match else "",
    }


def find_missing_info(
    details: list[ResumeDetail],
    user_details: dict[str, str] | None = None,
) -> list[str]:
    """List important details absent from both the selected resume and user input."""
    provided = {k: (v or "").strip() for k, v in (user_details or {}).items()}
    all_text = "\n".join(d.text for d in details)
    if any(provided.values()):
        all_text += "\n" + "\n".join(provided.values())

    missing: list[str] = []
    if not provided.get("name") and not extract_contact_fields(details)["name"]:
        missing.append("Full name")
    if not _EMAIL.search(all_text):
        missing.append("Email address")
    if not _PHONE.search(all_text):
        missing.append("Phone number")

    experience_text = "\n".join(d.text for d in details if d.section == "experience")
    user_notes = provided.get("notes", "")
    if not _YEAR.search(experience_text) and not _YEAR.search(user_notes):
        missing.append("Employment dates (year ranges)")

    education_text = "\n".join(d.text for d in details if d.section == "education")
    if not education_text and not provided.get("education"):
        missing.append("Education (degree, institution, year)")

    skills_text = "\n".join(d.text for d in details if d.section == "skills")
    if not skills_text and not any(
        skill.casefold() in all_text.casefold() for skill in SKILLS_DICTIONARY
    ):
        missing.append("Skills")

    return missing


def choose_section_order(job_description: str) -> tuple[list[str], str]:
    """Return (ordered section keys, short tailoring explanation) from JD emphasis."""
    jd = (job_description or "").casefold()
    scores = {
        key: sum(jd.count(term) for term in terms)
        for key, terms in JD_EMPHASIS.items()
    }
    order = list(DEFAULT_ORDER)

    if scores["experience"] > scores["skills"] and scores["experience"] > 0:
        order.remove("experience")
        order.insert(order.index("skills"), "experience")
    if scores["projects"] > scores["experience"] and scores["projects"] > 0:
        order.remove("projects")
        order.insert(order.index("experience"), "projects")
    if scores["education"] > 0 and scores["education"] >= scores["skills"]:
        order.remove("education")
        anchor = "projects" if "projects" in order[:4] else "experience"
        order.insert(order.index(anchor), "education")

    emphasized = [key for key in ("experience", "skills", "projects", "education")
                  if scores[key] > 0]
    if emphasized:
        note = (
            "Section order and headings were tailored to emphasize "
            + ", ".join(emphasized[:3])
            + " from the job description."
        )
    else:
        note = "Standard section order used; no strong section emphasis detected in the job description."
    return order, note


def _tailored_heading(section: str, job_description: str) -> str:
    jd = (job_description or "").casefold()
    base = SECTION_TITLES.get(section, "Additional Details")
    if section == "experience" and "experience" in jd:
        return "Relevant Experience"
    if section == "skills" and ("technical" in jd or "tools" in jd):
        return "Technical Skills"
    if section == "education" and ("degree" in jd or "bachelor" in jd or "master" in jd):
        return "Education & Qualifications"
    return base


def _verified_skills(
    candidate_skills: list[str],
    evidence_text: str,
    matched_skills: list[str],
) -> list[str]:
    """Keep only skills explicitly found in the selected resume/user text."""
    lower = evidence_text.casefold()
    verified: list[str] = []
    for skill in dict.fromkeys([*matched_skills, *candidate_skills]):
        if not skill:
            continue
        needle = skill.casefold()
        if needle in lower and skill not in verified:
            verified.append(skill)
    return verified


def build_template_draft(
    *,
    selected_details: list[ResumeDetail],
    user_details: dict[str, str],
    job_description: str,
    matched_skills: list[str],
) -> tuple[str, str]:
    """Build a fact-bound template draft. Returns (draft_text, tailoring_note)."""
    provided = {k: (v or "").strip() for k, v in user_details.items()}
    contact = extract_contact_fields(selected_details)
    order, tailoring_note = choose_section_order(job_description)

    grouped: dict[str, list[str]] = {}
    for detail in selected_details:
        grouped.setdefault(detail.section, []).append(detail.text)
    if provided.get("education"):
        grouped.setdefault("education", []).append(provided["education"])
    if provided.get("certifications"):
        grouped.setdefault("certifications", []).append(provided["certifications"])
    if provided.get("notes"):
        grouped.setdefault("additional", []).append(provided["notes"])

    evidence_text = "\n".join(
        [d.text for d in selected_details]
        + [v for v in provided.values() if v]
    )

    name = provided.get("name") or contact["name"] or PLACEHOLDER
    contact_parts = [
        provided.get("email") or contact["email"],
        provided.get("phone") or contact["phone"],
        provided.get("location", ""),
        provided.get("links") or contact["links"],
    ]
    contact_line = " | ".join(part for part in contact_parts if part) or PLACEHOLDER

    blocks: list[str] = [name, contact_line]

    for section in order:
        if section == "header":
            continue
        lines = list(grouped.get(section, []))
        if section == "skills":
            verified = _verified_skills([], evidence_text, matched_skills)
            if verified and not any(
                skill.casefold() in "\n".join(lines).casefold() for skill in verified
            ):
                lines.insert(0, "Relevant skills: " + ", ".join(verified))
        if section == "experience" and lines and not _YEAR.search("\n".join(lines)):
            lines.append(f"{PLACEHOLDER}: add your employment dates")
        if not lines and section == "education":
            lines = [PLACEHOLDER]
        if not lines:
            continue
        blocks.append(_tailored_heading(section, job_description).upper())
        blocks.extend(lines)

    return "\n".join(blocks).strip(), tailoring_note


def is_draft_fact_bound(
    draft: str,
    allowed_text: str,
    missing_skills: list[str],
) -> bool:
    """Reject Gemini output that introduces unsupported facts or figures."""
    if not draft or len(draft.strip()) < 40:
        return False
    allowed = allowed_text.casefold()
    lower = draft.casefold()

    for year in set(_YEAR.findall(draft)):
        if year not in allowed:
            return False
    for pct in set(_PERCENT.findall(draft)):
        if pct.casefold() not in allowed:
            return False
    for skill in missing_skills:
        needle = skill.casefold()
        if needle in lower and needle not in allowed:
            return False
    if "as an ai" in lower or "i cannot" in lower:
        return False
    return True


def _gemini_draft(
    *,
    selected_details: list[ResumeDetail],
    user_details: dict[str, str],
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
    api_key: str,
    model: str,
) -> str | None:
    """Ask Gemini to tailor wording/order strictly within allowed facts."""
    try:
        from google import genai
    except ImportError:
        return None

    selected_text = "\n".join(d.text for d in selected_details)
    user_text = "\n".join(f"{k}: {v}" for k, v in user_details.items() if (v or "").strip())
    allowed_text = selected_text + "\n" + user_text

    prompt = f"""You are a strict, truthful resume editor creating an editable draft for ONE job.

ABSOLUTE RULES:
- Use ONLY facts written in ALLOWED RESUME FACTS below and the user-supplied details.
- NEVER invent a name, email, phone, employer, job title, degree, school, certification, skill, achievement, metric, percentage, or date.
- NEVER add any of the MISSING skills listed below unless they literally appear in ALLOWED RESUME FACTS.
- If important information (name, contact details, employment dates, education) is missing, write the exact placeholder [Add details] in its place.
- Reorder sections and choose truthful section headings to fit the JOB DESCRIPTION, and tighten wording only where every fact remains in ALLOWED RESUME FACTS.
- Keep the candidate's own wording where possible. Do not include commentary, markdown fences, or explanations.
- Output plain text with section headings on their own lines, one fact per line.

JOB DESCRIPTION (for section order and terminology only):
{job_description[:GEMINI_MAX_CHARS]}

VERIFIED MATCHED SKILLS (only if present in ALLOWED RESUME FACTS):
{", ".join(matched_skills) or "None"}

MISSING SKILLS (DO NOT ADD):
{", ".join(missing_skills) or "None"}

ALLOWED RESUME FACTS (selected by the user):
{selected_text[:GEMINI_MAX_CHARS]}

USER-SUPPLIED DETAILS:
{user_text[:GEMINI_MAX_CHARS] or "None"}
"""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model, contents=prompt)
        draft = (response.text or "").strip()
        draft = re.sub(r"^```(?:text|plaintext)?\s*|\s*```$", "", draft, flags=re.IGNORECASE).strip()
    except Exception:
        return None

    return draft if is_draft_fact_bound(draft, allowed_text, missing_skills) else None


def generate_resume_draft(
    *,
    selected_details: list[ResumeDetail],
    user_details: dict[str, str],
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
    prefer_gemini: bool = True,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str, str]:
    """Return (draft_text, source, note) where source is 'Gemini' or 'Template'."""
    key = (api_key if api_key is not None else get_gemini_api_key()).strip()
    chosen_model = (model or get_gemini_model() or GEMINI_DEFAULT_MODEL).strip()

    if prefer_gemini and key:
        ai_draft = _gemini_draft(
            selected_details=selected_details,
            user_details=user_details,
            job_description=job_description,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            api_key=key,
            model=chosen_model,
        )
        if ai_draft:
            return ai_draft, "Gemini", "Tailored wording generated with Gemini and checked against your supplied facts."

    draft, tailoring_note = build_template_draft(
        selected_details=selected_details,
        user_details=user_details,
        job_description=job_description,
        matched_skills=matched_skills,
    )
    if prefer_gemini and not key:
        note = (
            "Gemini API key is not configured, so a basic template-based draft was "
            "created from your selected resume lines. " + tailoring_note
        )
    elif prefer_gemini:
        note = (
            "Gemini output did not pass the fact-boundary check, so a basic "
            "template-based draft was created instead. " + tailoring_note
        )
    else:
        note = "Basic template-based draft created from your selected resume lines. " + tailoring_note
    return draft, "Template", note


def _is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or PLACEHOLDER in stripped:
        return False
    if _heading_key(stripped):
        return True
    return (
        len(stripped) <= 60
        and stripped == stripped.upper()
        and any(ch.isalpha() for ch in stripped)
        and not _BULLET.match(stripped)
    )


def _format_inline(text: str, placeholder_color: str) -> str:
    escaped = html.escape(text)
    return escaped.replace(
        html.escape(PLACEHOLDER),
        f"<font color='{placeholder_color}'><b>{html.escape(PLACEHOLDER)}</b></font>",
    )


def render_draft_pdf(draft_text: str) -> bytes:
    """Render the user-edited draft as a PDF using ReportLab."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="ResumeIQ Tailored Resume Draft",
    )
    styles = getSampleStyleSheet()
    name_style = ParagraphStyle(
        "RQName", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=17, leading=21, textColor=colors.HexColor("#0F172A"), spaceAfter=4,
    )
    contact_style = ParagraphStyle(
        "RQContact", parent=styles["Normal"], fontSize=9.5, leading=13,
        textColor=colors.HexColor("#475569"), spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "RQHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11, leading=14, textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "RQBody", parent=styles["Normal"], fontSize=9.5, leading=13.5,
        textColor=colors.HexColor("#1E293B"), spaceAfter=3,
    )

    story: list = []
    lines = [line.strip() for line in (draft_text or "").splitlines()]
    first_is_name = bool(lines) and not _is_heading_line(lines[0])
    for index, line in enumerate(lines):
        if not line:
            continue
        formatted = _format_inline(line, "#C4355D")
        if index == 0 and first_is_name:
            story.append(Paragraph(formatted, name_style))
        elif index == 1 and first_is_name and not _is_heading_line(line):
            story.append(Paragraph(formatted, contact_style))
        elif _is_heading_line(line):
            story.append(Paragraph(formatted, heading_style))
        else:
            story.append(Paragraph(formatted, body_style))

    if not story:
        story.append(Paragraph(PLACEHOLDER, body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<font size=8 color='#64748B'>ResumeIQ editable draft — review all details before submitting.</font>",
        body_style,
    ))

    def _footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#94A3B8"))
        canvas.drawString(0.75 * inch, 0.4 * inch,
                          "ResumeIQ — editable draft, review before submitting")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()


def render_draft_docx(draft_text: str) -> bytes:
    """Render the user-edited draft as a DOCX using python-docx."""
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    def _add_runs(paragraph, text: str) -> None:
        parts = text.split(PLACEHOLDER)
        for i, part in enumerate(parts):
            if part:
                paragraph.add_run(part)
            if i < len(parts) - 1:
                run = paragraph.add_run(PLACEHOLDER)
                run.bold = True
                run.font.color.rgb = RGBColor(0xC4, 0x35, 0x5D)

    lines = [line.strip() for line in (draft_text or "").splitlines()]
    first_is_name = bool(lines) and not _is_heading_line(lines[0])
    for index, line in enumerate(lines):
        if not line:
            continue
        if index == 0 and first_is_name:
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(line)
            run.bold = True
            run.font.size = Pt(16)
            run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        elif index == 1 and first_is_name and not _is_heading_line(line):
            paragraph = doc.add_paragraph()
            _add_runs(paragraph, line)
            paragraph.paragraph_format.space_after = Pt(8)
        elif _is_heading_line(line):
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(line)
            run.bold = True
            run.font.size = Pt(11)
            run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
            paragraph.paragraph_format.space_before = Pt(9)
            paragraph.paragraph_format.space_after = Pt(3)
        else:
            paragraph = doc.add_paragraph()
            _add_runs(paragraph, line)
            paragraph.paragraph_format.space_after = Pt(2)

    if not lines:
        _add_runs(doc.add_paragraph(), PLACEHOLDER)

    footer = doc.add_paragraph()
    note = footer.add_run("ResumeIQ editable draft — review all details before submitting.")
    note.italic = True
    note.font.size = Pt(8)
    note.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def safe_resume_filename(original_filename: str, extension: str) -> str:
    """Return a safe downloadable filename for a tailored draft."""
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", original_filename or "resume").strip("._")
    stem = stem.rsplit(".", 1)[0] if "." in stem else stem
    return f"{stem or 'resume'}_tailored_draft.{extension}"
