"""Tests for PDF extraction, validation, and PDF report generation."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from io import BytesIO

import pdfplumber
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from backend.pdf_extractor import (
    PDFExtractionError,
    extract_text_from_pdf,
    validate_pdf_upload,
)
from backend.report_generator import AnalysisRecord, generate_pdf_report


def make_pdf(texts: list[str], draw_shapes: bool = False) -> bytes:
    """Create a real text-based (or shape-only) PDF in memory with ReportLab."""
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=LETTER)
    for page_text in texts:
        if draw_shapes:
            pdf.rect(100, 100, 200, 200, stroke=1, fill=0)
        else:
            y = 740
            for line in page_text.splitlines():
                pdf.drawString(72, y, line)
                y -= 16
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


class PDFExtractorTests(unittest.TestCase):
    def test_valid_multi_page_pdf_extraction(self):
        pdf_bytes = make_pdf(["Python SQL Pandas", "Power BI Tableau"])
        text = extract_text_from_pdf(pdf_bytes)
        self.assertIn("python sql pandas", text)
        self.assertIn("power bi tableau", text)

    def test_invalid_pdf(self):
        with self.assertRaises(PDFExtractionError) as ctx:
            extract_text_from_pdf(b"this is not a pdf")
        self.assertIn("Invalid or corrupted PDF", str(ctx.exception))

    def test_corrupted_pdf(self):
        valid = make_pdf(["Python SQL"])
        with self.assertRaises(PDFExtractionError):
            extract_text_from_pdf(valid[: len(valid) // 2])

    def test_empty_or_scanned_pdf(self):
        with self.assertRaises(PDFExtractionError) as ctx:
            extract_text_from_pdf(make_pdf(["", ""], draw_shapes=True))
        self.assertIn("No selectable text", str(ctx.exception))

    def test_upload_validation(self):
        validate_pdf_upload("resume.pdf", "application/pdf")
        with self.assertRaises(PDFExtractionError):
            validate_pdf_upload("resume.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        with self.assertRaises(PDFExtractionError):
            validate_pdf_upload("resume.pdf", "image/png")


class PDFReportTests(unittest.TestCase):
    def test_report_contains_all_required_sections(self):
        record = AnalysisRecord(
            resume_filename="sample_resume.pdf",
            job_description="Need Python, SQL, Tableau and Machine Learning.",
            final_score=77.0,
            skill_coverage=80.0,
            text_similarity=70.0,
            matched_skills=["Python", "SQL"],
            missing_skills=["Tableau", "Machine Learning"],
            suggestions=["Add relevant Tableau experience if you genuinely have it."],
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        pdf_bytes = generate_pdf_report(record)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 1000)
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        for expected in [
            "sample_resume.pdf",
            "Need Python, SQL, Tableau",
            "77/100",
            "80.0%",
            "70.0%",
            "Matched Skills",
            "Missing Skills",
            "AI Suggestions",
            "2026-01-01",
            "Tableau",
        ]:
            self.assertIn(expected, text)

    def test_report_handles_uncalculable_score(self):
        record = AnalysisRecord(
            resume_filename="resume.pdf",
            job_description="Generic prose without skills.",
            final_score=None,
            skill_coverage=None,
            text_similarity=12.5,
            matched_skills=[],
            missing_skills=[],
            suggestions=["Add a skills section."],
            created_at="2026-01-01 00:00:00",
        )
        pdf_bytes = generate_pdf_report(record)
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        self.assertIn("Not calculable", text)
        self.assertIn("12.5%", text)


if __name__ == "__main__":
    unittest.main()
