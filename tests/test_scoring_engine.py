"""Tests for TF-IDF similarity, the 70/30 scoring formula, and AI fallback."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType
from unittest import mock

from backend.ai_suggestions import generate_suggestions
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


if __name__ == "__main__":
    unittest.main()
