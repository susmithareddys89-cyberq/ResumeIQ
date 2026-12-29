"""Tests for TF-IDF similarity, the 70/30 scoring formula, and AI fallback."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from backend.ai_suggestions import generate_suggestions
from backend.chat_assistant import RULE_BASED_NOTICE, chat_response
from backend.job_descriptions import JOB_DESCRIPTIONS, find_example_description
from backend.skill_matcher import detect_skills
from backend.scoring_engine import (
    NO_REQUIREMENTS_MESSAGE,
    analyze_resume,
    calculate_final_score,
    calculate_skill_coverage,
)
from backend.similarity_engine import calculate_text_similarity


class SimilarityAndScoringTests(unittest.TestCase):
    def test_tfidf_similarity_range_and_identical_text(self):
        self.assertAlmostEqual(calculate_text_similarity("python sql", "python sql"), 100.0, places=1)
        self.assertEqual(calculate_text_similarity("", "python sql"), 0.0)
        self.assertEqual(calculate_text_similarity("python sql", ""), 0.0)
        self.assertEqual(calculate_text_similarity("the and of", "the and of"), 0.0)
        sim = calculate_text_similarity("python sql pandas", "python sql tableau")
        self.assertGreater(sim, 0.0)
        self.assertLess(sim, 100.0)

    def test_exact_final_score_formula_from_specification(self):
        coverage = calculate_skill_coverage(["Python", "SQL"], ["Python", "SQL", "Tableau", "Power BI"])
        self.assertAlmostEqual(coverage, 50.0)
        self.assertAlmostEqual(calculate_final_score(80.0, 70.0), 77.0)
        self.assertAlmostEqual(calculate_final_score(50.0, 20.0), 41.0)

    def test_end_to_end_analysis(self):
        resume = "Python SQL Power BI Excel Pandas reporting."
        jd = "Python SQL Tableau Power BI Machine Learning required for reporting."
        result = analyze_resume(resume, jd)
        self.assertEqual(result.matched_skills, ["Power BI", "Python", "SQL"])
        self.assertEqual(result.missing_skills, ["Machine Learning", "Tableau"])
        self.assertAlmostEqual(result.skill_coverage, 60.0)
        self.assertIsNotNone(result.final_score)
        self.assertAlmostEqual(
            result.final_score,
            (result.skill_coverage * 0.70) + (result.text_similarity * 0.30),
            places=2,
        )
        self.assertIn("70%", result.explanation)

    def test_no_identifiable_requirements_is_handled_safely(self):
        result = analyze_resume(
            "Python SQL analyst experience",
            "We value collaboration, clear writing, and careful attention to detail.",
        )
        self.assertEqual(result.matched_skills, [])
        self.assertEqual(result.missing_skills, [])
        self.assertIsNone(result.skill_coverage)
        self.assertIsNone(result.final_score)
        self.assertEqual(result.explanation, NO_REQUIREMENTS_MESSAGE)

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            analyze_resume("   ", "Python SQL")
        with self.assertRaises(ValueError):
            analyze_resume("Python SQL", "   ")


class GeminiFallbackTests(unittest.TestCase):
    def test_fallback_without_api_key(self):
        suggestions, source = generate_suggestions(
            resume_text="python sql",
            job_description="python sql tableau",
            matched_skills=["Python", "SQL"],
            missing_skills=["Tableau"],
            api_key="",
        )
        self.assertEqual(source, "Rule-based")
        self.assertTrue(suggestions)
        self.assertTrue(any("Tableau" in item for item in suggestions))

    def test_fallback_when_gemini_unavailable(self):
        fake_genai = ModuleType("google.genai")

        class Models:
            def generate_content(self, **kwargs):
                raise RuntimeError("API unavailable")

        class Client:
            def __init__(self, api_key):
                self.models = Models()

        fake_genai.Client = Client  # type: ignore[attr-defined]
        fake_google = ModuleType("google")
        fake_google.genai = fake_genai  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
            suggestions, source = generate_suggestions(
                resume_text="python sql",
                job_description="python sql tableau",
                matched_skills=["Python", "SQL"],
                missing_skills=["Tableau"],
                api_key="test-key",
                model="gemini-2.5-flash",
            )
        self.assertEqual(source, "Rule-based")
        self.assertTrue(suggestions)
        self.assertTrue(any("Tableau" in item for item in suggestions))


class JobDescriptionLookupTests(unittest.TestCase):
    def test_case_insensitive_lookup_and_unknown_title(self):
        title, description = find_example_description("  data analyst  ")
        self.assertEqual(title, "Data Analyst")
        self.assertIn("Example Job Description", description)
        self.assertIsNone(find_example_description("Nurse Practitioner"))

    def test_every_example_has_recognized_skills(self):
        for title, description in JOB_DESCRIPTIONS.items():
            with self.subTest(title=title):
                self.assertIn("Example", description)
                self.assertGreater(len(detect_skills(description)), 0)

    def test_streamlit_lookup_autofill_edit_and_unknown_title(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30).run()
        at.query_params["page"] = "Analysis"
        at.run()
        at.selectbox("example_title").set_value("Data Analyst").run()
        self.assertEqual(at.session_state["job_title"], "Data Analyst")
        self.assertIn("Example Job Description", at.session_state["job_description"])
        self.assertTrue(any("Example description for Data Analyst" in c.value for c in at.caption))

        # User can edit the auto-filled example before analysis.
        at.text_area("job_description").set_value("Custom Python SQL requirements").run()
        self.assertEqual(at.session_state["job_description"], "Custom Python SQL requirements")

        # Unknown title asks the user to paste a description, preserving the user's own edits.
        at.text_input("job_title").set_value("Nurse Practitioner").run()
        self.assertTrue(any("not in the built-in example list" in i.value for i in at.info))
        self.assertEqual(at.session_state["job_description"], "Custom Python SQL requirements")

        # Switching away from an unedited loaded example clears the stale example text.
        at.text_input("job_title").set_value("Data Analyst").run()
        at.text_input("job_title").set_value("Nurse Practitioner").run()
        self.assertEqual(at.session_state["job_description"], "")


class ChatAssistantTests(unittest.TestCase):
    def setUp(self):
        self.context = {
            "resume_filename": "resume.pdf",
            "resume_text": "python sql pandas",
            "job_description": "python sql tableau",
            "matched_skills": ["Python", "SQL"],
            "missing_skills": ["Tableau"],
            "skill_coverage": 66.67,
            "text_similarity": 50.0,
            "final_score": 61.67,
            "explanation": "Final Score = (70% x 66.7) + (30% x 50.0)",
            "suggestions": ["Add relevant Tableau experience if you genuinely have it."],
        }

    def test_rule_based_answers_are_grounded_and_truthful(self):
        answer, source = chat_response(
            question="How is my score calculated?", history=[], context=self.context, api_key=""
        )
        self.assertEqual(source, "Rule-based")
        self.assertIn("62/100", answer)
        self.assertIn("70%", answer)
        self.assertIn(RULE_BASED_NOTICE, answer)

        answer, _ = chat_response(
            question="What skills am I missing?", history=[], context=self.context, api_key=""
        )
        self.assertIn("Tableau", answer)

        answer, _ = chat_response(
            question="Do I have Tableau?", history=[], context=self.context, api_key=""
        )
        self.assertIn("not found in your resume", answer)
        self.assertNotIn("Yes", answer)

        answer, _ = chat_response(
            question="Do I have Python?", history=[], context=self.context, api_key=""
        )
        self.assertIn("Yes", answer)
        self.assertIn("Python", answer)

        answer, _ = chat_response(
            question="Do I have Kubernetes?", history=[], context=self.context, api_key=""
        )
        self.assertNotIn("Yes", answer)
        self.assertIn("could not verify", answer)

    def test_gemini_failure_falls_back_to_rule_based(self):
        fake_genai = ModuleType("google.genai")

        class Models:
            def generate_content(self, **kwargs):
                raise RuntimeError("no network")

        class Client:
            def __init__(self, api_key):
                self.models = Models()

        fake_genai.Client = Client  # type: ignore[attr-defined]
        fake_google = ModuleType("google")
        fake_google.genai = fake_genai  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
            answer, source = chat_response(
                question="What did I miss?",
                history=[],
                context=self.context,
                api_key="test-key",
                model="gemini-2.5-flash",
            )
        self.assertEqual(source, "Rule-based")
        self.assertIn("Tableau", answer)

    def test_gemini_success_uses_grounded_prompt(self):
        captured = {}

        class Models:
            def generate_content(self, **kwargs):
                captured["prompt"] = kwargs["contents"]
                return type("Resp", (), {"text": "Your matched skills are Python and SQL."})()

        fake_genai = ModuleType("google.genai")
        fake_genai.Client = type("Client", (), {"__init__": lambda self, api_key: setattr(self, "models", Models())})  # type: ignore[attr-defined]
        fake_google = ModuleType("google")
        fake_google.genai = fake_genai  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
            answer, source = chat_response(
                question="Which skills matched?",
                history=[{"role": "user", "content": "Hello"}],
                context=self.context,
                api_key="test-key",
                model="gemini-2.5-flash",
            )
        self.assertEqual(source, "Gemini")
        self.assertIn("Python and SQL", answer)
        self.assertIn("Never invent", captured["prompt"])
        self.assertIn("Matched skills: Python, SQL", captured["prompt"])

    def test_streamlit_chat_session_only_and_cleared_on_reset(self):
        from io import BytesIO
        from reportlab.pdfgen import canvas
        from streamlit.testing.v1 import AppTest

        buf = BytesIO()
        c = canvas.Canvas(buf)
        c.drawString(72, 740, "Python SQL Pandas")
        c.showPage()
        c.save()

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        at.query_params["page"] = "Analysis"
        at.run()
        at.file_uploader[0].set_value(("resume.pdf", buf.getvalue(), "application/pdf"))
        at.text_area("job_description").set_value("Python SQL Tableau")
        at.button("analyze_btn").click().run()
        self.assertIn("chat_context", at.session_state)
        saved_ids = [at.session_state["current_analysis"]["analysis_id"]]

        at.chat_input[0].set_value("What skills are missing?").run()
        messages = at.session_state["chat_messages"]
        self.assertEqual(len(messages), 2)
        self.assertIn("Tableau", messages[1]["content"])
        self.assertEqual(len(at.chat_message), 2)

        # New analysis clears chat and in-memory resume context.
        at.button("analyze_btn").click().run()
        saved_ids.append(at.session_state["current_analysis"]["analysis_id"])
        self.assertEqual(at.session_state.get("chat_messages"), [])
        self.assertEqual(at.session_state.get("chat_context").get("resume_filename"), "resume.pdf")

        # Reset clears chat, context, and inputs.
        at.button("reset_btn").click().run()
        self.assertNotIn("chat_messages", at.session_state)
        self.assertNotIn("chat_context", at.session_state)
        self.assertNotIn("current_analysis", at.session_state)

        from database.operations import delete_analysis

        for item_id in saved_ids:
            delete_analysis(item_id)


class DashboardAnalyticsTests(unittest.TestCase):
    def test_timeline_uses_only_explicit_year_ranges(self):
        from backend.dashboard_analytics import extract_experience_timeline

        entries = extract_experience_timeline([
            "Data Analyst, Acme Corp",
            "2019 - 2023 Built reporting dashboards",
            "2023 - Present Senior Analyst",
        ])
        self.assertEqual(len(entries), 2)
        self.assertEqual((entries[0]["start"], entries[0]["end"]), (2019, 2023))
        self.assertEqual(entries[0]["duration"], 5)
        self.assertTrue(entries[1]["is_current"])
        self.assertEqual(extract_experience_timeline(["Worked on analytics projects"]), [])

    def test_signals_report_not_enough_information_when_evidence_absent(self):
        from backend.dashboard_analytics import calculate_signal_scores

        signals = calculate_signal_scores("python sql pandas", ["Python", "SQL"], ["Tableau"])
        self.assertEqual(signals["Technical Skills"]["value"], 66.7)
        self.assertIsNone(signals["Leadership"]["value"])
        self.assertIsNone(signals["Collaboration"]["value"])

        evidenced = calculate_signal_scores(
            "Led a team and collaborated with cross-functional stakeholders", ["Python"], ["Tableau"]
        )
        self.assertGreater(evidenced["Leadership"]["value"], 0)
        self.assertGreater(evidenced["Collaboration"]["value"], 0)

    def test_skill_gap_categories_are_derived_not_fabricated(self):
        from backend.dashboard_analytics import build_heatmap_matrix, classify_skill_gaps

        rows = classify_skill_gaps(
            ["Python", "Power BI"],
            ["Tableau", "Data Visualization", "Kubernetes"],
            "python power bi built data visualization charts",
        )
        by_skill = {row["skill"]: row["category"] for row in rows}
        self.assertEqual(by_skill["Python"], "Matched")
        self.assertEqual(by_skill["Power BI"], "Matched")
        self.assertEqual(by_skill["Tableau"], "Partial Match")  # related alternative: Power BI
        self.assertEqual(by_skill["Data Visualization"], "Keyword Gap")  # "visualization" token
        self.assertEqual(by_skill["Kubernetes"], "Missing")
        categories, skills, matrix, notes = build_heatmap_matrix(rows)
        self.assertEqual(len(categories), 4)
        self.assertEqual(len(skills), 5)
        self.assertEqual(len(matrix), 4)
        self.assertTrue(all(len(row) == 5 for row in matrix))

    def test_ats_checks_use_real_pdf_diagnostics(self):
        from backend.dashboard_analytics import evaluate_ats_checks

        diagnostics = {
            "fonts": ["Helvetica"],
            "table_count": 0,
            "has_contact_header": True,
            "page_count": 1,
        }
        checks = {c["name"]: c for c in evaluate_ats_checks(diagnostics, 80.0)}
        self.assertEqual(checks["Font Check"]["status"], "pass")
        self.assertEqual(checks["Header Parsing"]["status"], "pass")
        self.assertEqual(checks["Table Detection"]["status"], "pass")
        self.assertEqual(checks["Keyword Coverage"]["status"], "pass")

        missing_diagnostics = {c["name"]: c for c in evaluate_ats_checks(None, None)}
        self.assertEqual(missing_diagnostics["Font Check"]["status"], "warning")
        self.assertIn("unavailable", missing_diagnostics["Font Check"]["description"])

    def test_bullet_feedback_never_invents_metrics(self):
        from backend.dashboard_analytics import build_bullet_feedback

        feedback = build_bullet_feedback(
            raw_lines=["• Built dashboards in Power BI for the reporting team"],
            resume_text="built dashboards in power bi for the reporting team",
            job_description="Python SQL Power BI Tableau",
            matched_skills=["Power BI"],
            missing_skills=["Tableau"],
            api_key="",
        )
        self.assertEqual(len(feedback["items"]), 1)
        self.assertIn("Power BI", feedback["items"][0]["original"])
        self.assertNotIn("%", feedback["items"][0]["suggested"])
        self.assertIn("No quantifiable achievements", feedback["quantifiable_note"])

    def test_all_dashboard_pages_render_without_errors(self):
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        for page in ("Analysis", "My Resumes", "Job Postings", "Reports", "Settings", "Dashboard"):
            at.query_params["page"] = page
            at.run()
            self.assertFalse(at.exception, f"Exception on {page}: {at.exception}")
            self.assertFalse(at.error, f"Error on {page}: {[e.value for e in at.error]}")


if __name__ == "__main__":
    unittest.main()
