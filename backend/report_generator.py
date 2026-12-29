"""Professional PDF analysis report generation using ReportLab."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

NAVY = colors.HexColor("#1e3a8a")
MUTED = colors.HexColor("#475569")
BORDER = colors.HexColor("#dbeafe")

MAX_JD_CHARS = 6000


@dataclass
class AnalysisRecord:
    """All fields required for a downloadable PDF report."""

    resume_filename: str
    job_description: str
    final_score: float | None
    skill_coverage: float | None
    text_similarity: float
    matched_skills: list[str]
    missing_skills: list[str]
    suggestions: list[str]
    created_at: datetime | str
    diagnostics: dict | None = None


def safe_report_filename(resume_filename: str) -> str:
    """Return a safe PDF download name based on the resume filename."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", resume_filename).strip("._")
    base = re.sub(r"\.pdf$", "", base, flags=re.IGNORECASE) or "resume"
    return f"ResumeIQ_report_{base}.pdf"


def _bullets(items: list[str], empty_text: str, style: ParagraphStyle) -> list[Paragraph]:
    if not items:
        return [Paragraph(f"<i>{html.escape(empty_text)}</i>", style)]
    return [Paragraph(f"• {html.escape(item)}", style) for item in items]


def generate_pdf_report(record: AnalysisRecord) -> bytes:
    """Build a clean, professional PDF report and return its bytes."""
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "RQTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=25, textColor=NAVY, spaceAfter=6,
    )
    subtitle = ParagraphStyle(
        "RQSubtitle", parent=styles["Normal"], fontName="Helvetica",
        fontSize=10, leading=14, textColor=MUTED, spaceAfter=14,
    )
    heading = ParagraphStyle(
        "RQHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=12.5, leading=17, textColor=NAVY, spaceBefore=12, spaceAfter=5,
    )
    body = ParagraphStyle(
        "RQBody", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1e293b"), spaceAfter=4,
    )
    bullet = ParagraphStyle(
        "RQBullet", parent=body, leftIndent=14, firstLineIndent=-10, spaceAfter=3,
    )

    story: list = [
        Paragraph("ResumeIQ - AI Resume Analyzer", title),
        Paragraph("Resume-to-job-description comparison report", subtitle),
    ]

    created_at = (
        record.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")
        if isinstance(record.created_at, datetime)
        else str(record.created_at)
    )
    score_text = (
        f"{int(round(record.final_score))}/100"
        if record.final_score is not None
        else "Not calculable (no identifiable job requirements)"
    )
    coverage_text = (
        f"{record.skill_coverage:.1f}%"
        if record.skill_coverage is not None
        else "Not available"
    )

    for label, value in [
        ("Resume filename", record.resume_filename),
        ("Analysis date", created_at),
        ("Final match score", score_text),
        ("Skill coverage (70% weight)", coverage_text),
        ("Text similarity (30% weight)", f"{record.text_similarity:.1f}%"),
    ]:
        story.append(Paragraph(f"<b>{html.escape(label)}:</b> {html.escape(value)}", body))

    story.append(Spacer(1, 8))
    story.append(Paragraph("Job Description", heading))
    jd = record.job_description.strip() or "Not provided."
    if len(jd) > MAX_JD_CHARS:
        jd = jd[:MAX_JD_CHARS] + " ... [truncated for report length]"
    story.append(Paragraph(html.escape(jd).replace("\n", "<br/>"), body))

    story.append(Paragraph("Matched Skills <font color='#009970'>(annotated: found)</font>", heading))
    story.extend(
        [Paragraph(f"• <font color='#008A66'><b>{html.escape(item)}</b></font>", bullet)
         for item in record.matched_skills]
        or [Paragraph("<i>None detected.</i>", bullet)]
    )

    story.append(Paragraph("Missing Skills <font color='#C4355D'>(annotated: gap)</font>", heading))
    story.extend(
        [Paragraph(f"• <font color='#C4355D'><b>{html.escape(item)}</b></font>", bullet)
         for item in record.missing_skills]
        or [Paragraph("<i>None detected.</i>", bullet)]
    )

    story.append(Paragraph("AI Suggestions", heading))
    story.extend(_bullets(record.suggestions, "No suggestions available.", bullet))

    if record.diagnostics:
        story.append(Paragraph("Annotated PDF Formatting Signals", heading))
        diag = record.diagnostics
        fonts = ", ".join(diag.get("fonts") or []) or "Not detected"
        story.append(Paragraph(f"<b>Embedded fonts:</b> {html.escape(fonts)}", body))
        story.append(Paragraph(f"<b>Detected tables:</b> {int(diag.get('table_count', 0))}", body))
        story.append(
            Paragraph(
                "<b>Contact header:</b> "
                + ("Found in top lines" if diag.get("has_contact_header") else "Not found in top lines"),
                body,
            )
        )
        story.append(Paragraph(f"<b>Pages:</b> {int(diag.get('page_count', 0))}", body))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "<i>Note: The match score is a project-defined heuristic using 70% "
            "skill coverage and 30% TF-IDF cosine similarity. It is not a "
            "commercial ATS score or a prediction of hiring success.</i>",
            ParagraphStyle("RQFooter", parent=body, fontSize=8, textColor=MUTED,
                           borderColor=BORDER, borderWidth=0.5, borderPadding=6),
        )
    )

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="ResumeIQ Analysis Report",
        author="ResumeIQ",
    )
    doc.build(story)
    return buffer.getvalue()
