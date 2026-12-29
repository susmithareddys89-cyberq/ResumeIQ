"""Tests for the optional, truthful session-only tailored resume builder."""

from __future__ import annotations

import sys
import types
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

from reportlab.pdfgen import canvas

from backend.resume_builder import (
    PLACEHOLDER,
    build_template_draft,
    choose_section_order,
    extract_contact_fields,
    find_missing_info,
    generate_resume_draft,
    is_draft_fact_bound,
    parse_resume_details,
    render_draft_docx,
    render_draft_pdf,
    safe_resume_filename,
)

SAMPLE_LINES = [
    "Jane Doe | jane@example.com | +1 555 123 4567 | linkedin.com/in/janedoe",
    "SUMMARY",
    "Data analyst with reporting experience.",
    "SKILLS",
    "Python, SQL, Power BI",
    "EXPERIENCE",
    "2019 - 2023 Analyst, Acme Corp",
    "• Built Power BI dashboards for the finance team",
    "• Wrote SQL queries for weekly reporting",
    "EDUCATION",
    "BSc Statistics, State University, 2019",
]


def _sample_details():
    return parse_resume_details(SAMPLE_LINES)


class ResumeBuilderLogicTests(unittest.TestCase):
    def test_parsing_is_verbatim_and_selectable(self):
        details = _sample_details()
        self.assertTrue(all(d.text in SAMPLE_LINES for d in details))
        self.assertEqual(len(details), len(SAMPLE_LINES) - 4)  # 4 section headings
        sections = {d.section for d in details}
        self.assertIn("header", sections)
        self.assertIn("skills", sections)
        self.assertIn("experience", sections)
        self.assertIn("education", sections)

    def test_contact_extraction_only_uses_literal_text(self):
        contact = extract_contact_fields(_sample_details())
        self.assertEqual(contact["email"], "jane@example.com")
        self.assertEqual(contact["phone"], "+1 555 123 4567")
        self.assertEqual(contact["links"], "linkedin.com/in/janedoe")
        self.assertTrue(contact["name"])

    def test_missing_info_is_detected_and_resolved_by_user_input(self):
        minimal = parse_resume_details(["• Built dashboards"])
        missing = find_missing_info(minimal, {})
        for item in ("Full name", "Email address", "Phone number",
                     "Employment dates (year ranges)", "Education (degree, institution, year)"):
            self.assertIn(item, missing)

        resolved = find_missing_info(minimal, {
            "name": "Alex",
            "email": "alex@example.com",
            "phone": "+1 555 999 0000",
            "education": "BSc, Example University, 2020",
            "notes": "2018 - Present Analyst",
        })
        self.assertEqual(resolved, [])

    def test_section_order_follows_job_description_emphasis(self):
        order_exp, _ = choose_section_order("Need 5 years experience and deep experience in analytics")
        self.assertLess(order_exp.index("experience"), order_exp.index("skills"))

        order_skills, _ = choose_section_order("Technical skills: Python, SQL, tools, frameworks")
        self.assertLess(order_skills.index("skills"), order_skills.index("experience"))

        order_edu, _ = choose_section_order("Master degree required, university education, skills in Python")
        self.assertLess(order_edu.index("education"), order_edu.index("experience"))

    def test_template_draft_includes_only_selected_facts_and_marks_gaps(self):
        details = _sample_details()
        selected = [d for d in details if "Wrote SQL" not in d.text]
        draft, note = build_template_draft(
            selected_details=selected,
            user_details={},
            job_description="Data Analyst with experience in Python SQL and Tableau",
            matched_skills=["Python", "SQL", "Power BI"],
        )
        self.assertIn("Jane Doe", draft)
        self.assertIn("Built Power BI dashboards", draft)
        self.assertNotIn("Wrote SQL queries", draft)
        self.assertIn("RELEVANT EXPERIENCE", draft)
        self.assertNotIn("Tableau", draft)  # missing skill never added
        self.assertTrue(note)
        # When important details are missing, they are clearly marked.
        sparse_draft, _ = build_template_draft(
            selected_details=parse_resume_details(["• Built dashboards"]),
            user_details={},
            job_description="Data Analyst experience",
            matched_skills=[],
        )
        self.assertIn(PLACEHOLDER, sparse_draft)

    def test_user_supplied_details_appear_and_placeholders_disappear(self):
        details = parse_resume_details(["2019 - 2023 Analyst"])
        draft, _ = build_template_draft(
            selected_details=details,
            user_details={
                "name": "Sam Lee",
                "email": "sam@example.com",
                "phone": "+1 555 111 2222",
                "education": "BSc Computer Science, Example University, 2018",
                "certifications": "AWS Certified Cloud Practitioner",
            },
            job_description="Analyst with experience",
            matched_skills=[],
        )
        self.assertIn("Sam Lee", draft)
        self.assertIn("sam@example.com", draft)
        self.assertIn("BSc Computer Science", draft)
        self.assertIn("AWS Certified Cloud Practitioner", draft)
        self.assertNotIn(PLACEHOLDER, draft)

    def test_fact_boundary_guard_rejects_invented_details(self):
        allowed = "Jane Doe jane@example.com 2019 - 2023 Built Power BI dashboards"
        self.assertTrue(is_draft_fact_bound(
            "Jane Doe\njane@example.com\n2019 - 2023 Built Power BI dashboards",
            allowed, ["Tableau"],
        ))
        self.assertFalse(is_draft_fact_bound(
            "Jane Doe\n2019 - 2025 Built Power BI dashboards that cut costs by 42%",
            allowed, ["Tableau"],
        ))
        self.assertFalse(is_draft_fact_bound(
            "Jane Doe\n2019 - 2023 Built Power BI dashboards with Tableau",
            allowed, ["Tableau"],
        ))

    def test_gemini_unavailable_falls_back_to_template(self):
        draft, source, note = generate_resume_draft(
            selected_details=_sample_details(),
            user_details={},
            job_description="Data Analyst experience Python SQL",
            matched_skills=["Python", "SQL"],
            missing_skills=["Tableau"],
            prefer_gemini=True,
            api_key="",
        )
        self.assertEqual(source, "Template")
        self.assertIn("Gemini API key is not configured", note)
        self.assertIn("Jane Doe", draft)
        self.assertNotIn("Tableau", draft)

    def test_gemini_invented_fact_falls_back_to_template(self):
        fake_google = types.ModuleType("google")
        fake_genai = types.ModuleType("google.genai")

        class FakeClient:
            def __init__(self, api_key):
                pass

            @property
            def models(self):
                return self

            def generate_content(self, model, contents):
                return types.SimpleNamespace(
                    text="Jane Doe\n2020 - 2025 Led a team of 12 and saved 37% using Tableau"
                )

        fake_genai.Client = FakeClient
        with mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
            draft, source, note = generate_resume_draft(
                selected_details=_sample_details(),
                user_details={},
                job_description="Data Analyst experience",
                matched_skills=["Python"],
                missing_skills=["Tableau"],
                prefer_gemini=True,
                api_key="test-key",
            )
        self.assertEqual(source, "Template")
        self.assertIn("fact-boundary check", note)
        self.assertNotIn("Tableau", draft)

    def test_gemini_truthful_output_is_used(self):
        fake_google = types.ModuleType("google")
        fake_genai = types.ModuleType("google.genai")

        class FakeClient:
            def __init__(self, api_key):
                pass

            @property
            def models(self):
                return self

            def generate_content(self, model, contents):
                return types.SimpleNamespace(
                    text=(
                        "Jane Doe\njane@example.com\nRELEVANT EXPERIENCE\n"
                        "2019 - 2023 Built Power BI dashboards for the finance team\n"
                        "EDUCATION\n[Add details]"
                    )
                )

        fake_genai.Client = FakeClient
        with mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
            draft, source, _ = generate_resume_draft(
                selected_details=_sample_details(),
                user_details={},
                job_description="Data Analyst experience",
                matched_skills=["Power BI"],
                missing_skills=["Tableau"],
                prefer_gemini=True,
                api_key="test-key",
            )
        self.assertEqual(source, "Gemini")
        self.assertIn("RELEVANT EXPERIENCE", draft)

    def test_pdf_and_docx_exports_contain_edited_text(self):
        draft = "Jane Doe\njane@example.com\nEXPERIENCE\n2019 - 2023 Built dashboards\nEDUCATION\n[Add details]"
        pdf_bytes = render_draft_pdf(draft)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        with __import__("pdfplumber").open(BytesIO(pdf_bytes)) as pdf:
            pdf_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        self.assertIn("Jane Doe", pdf_text)
        self.assertIn(PLACEHOLDER, pdf_text)

        docx_bytes = render_draft_docx(draft)
        self.assertTrue(docx_bytes.startswith(b"PK"))
        from docx import Document
        doc = Document(BytesIO(docx_bytes))
        docx_text = "\n".join(p.text for p in doc.paragraphs)
        self.assertIn("Jane Doe", docx_text)
        self.assertIn("Built dashboards", docx_text)
        self.assertIn(PLACEHOLDER, docx_text)

    def test_safe_filename(self):
        self.assertEqual(safe_resume_filename("Jane Doe CV.pdf", "docx"), "Jane_Doe_CV_tailored_draft.docx")


class ResumeBuilderUITests(unittest.TestCase):
    @staticmethod
    def _make_pdf() -> bytes:
        buf = BytesIO()
        c = canvas.Canvas(buf)
        for index, line in enumerate(SAMPLE_LINES):
            c.drawString(60, 760 - index * 22, line)
        c.showPage()
        c.save()
        return buf.getvalue()

    def test_builder_flow_is_session_only_and_cleared_on_reset(self):
        from database.operations import delete_analysis
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=45).run()
        at.query_params["page"] = "Analysis"
        at.run()
        at.file_uploader[0].set_value(("jane.pdf", self._make_pdf(), "application/pdf"))
        at.text_area("job_description").set_value("Data Analyst with experience in Python SQL and Tableau")
        at.button("analyze_btn").click().run()
        self.assertFalse(at.exception)
        self.assertIn("chat_context", at.session_state)
        saved_ids = [at.session_state["current_analysis"]["analysis_id"]]

        # Open builder and generate a template draft from selected details.
        at.button("tailor_btn_results").click().run()
        self.assertTrue(at.session_state["show_resume_builder"])
        self.assertIn("rb_draft", at.session_state)

        at.button("rb_generate_btn").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(at.session_state["rb_draft_source"], "Template")
        self.assertIn("Jane Doe", at.session_state["rb_draft"])
        self.assertNotIn("Tableau", at.session_state["rb_draft"])
        download_labels = [b.label for b in at.get("download_button")]
        self.assertIn("Download Draft as PDF", download_labels)
        self.assertIn("Download Draft as DOCX", download_labels)

        # Editing the draft is reflected in session state; no DB schema changed.
        at.text_area("rb_draft").set_value("Edited Name\n[Add details]").run()
        self.assertEqual(at.session_state["rb_draft"], "Edited Name\n[Add details]")
        from database.connection import get_engine
        from sqlalchemy import inspect
        self.assertEqual(
            set(inspect(get_engine()).get_table_names()),
            {"analyses", "matched_skills", "missing_skills", "suggestions"},
        )

        # Reset clears the draft and builder state.
        at.button("reset_btn").click().run()
        self.assertNotIn("rb_draft", at.session_state)
        self.assertNotIn("show_resume_builder", at.session_state)
        for item_id in saved_ids:
            delete_analysis(item_id)


if __name__ == "__main__":
    unittest.main()
