"""Tests for skill detection, aliases, false positives, and missing skills."""

from __future__ import annotations

import unittest

from backend.skill_matcher import build_skill_pattern, detect_skills, match_skills


class SkillMatcherTests(unittest.TestCase):
    def test_example_from_specification(self):
        resume = "Python, SQL, Power BI, Excel, Pandas"
        jd = "Python, SQL, Tableau, Power BI, Machine Learning"
        matched, missing = match_skills(resume, jd)
        self.assertEqual(matched, ["Power BI", "Python", "SQL"])
        self.assertEqual(missing, ["Machine Learning", "Tableau"])

    def test_r_does_not_match_inside_react_or_r_and_d(self):
        pattern = build_skill_pattern("R")
        self.assertIsNotNone(pattern)
        self.assertFalse(pattern.search("react"))
        self.assertFalse(pattern.search("r&d"))
        self.assertFalse(pattern.search("br"))
        self.assertTrue(pattern.search("r programming"))
        self.assertTrue(pattern.search("r,"))
        detected = detect_skills("Built React apps and supported R&D")
        self.assertEqual(detected, ["React"])
        self.assertNotIn("R", detected)

    def test_c_does_not_match_c_plus_plus_or_c_sharp(self):
        self.assertFalse(build_skill_pattern("C").search("c++"))
        self.assertFalse(build_skill_pattern("C").search("c#"))
        self.assertTrue(build_skill_pattern("C").search("c programming"))
        self.assertEqual(detect_skills("Experience with C++ and C#"), ["C#", "C++"])

    def test_aliases_and_special_characters(self):
        self.assertEqual(detect_skills("Used JS and React.js"), ["JavaScript", "React"])
        self.assertEqual(detect_skills("Worked with .NET Core and Node.js"), [".NET", "Node.js"])
        self.assertEqual(detect_skills("Sklearn and pandas3"), ["Pandas", "Scikit-learn"])

    def test_duplicate_prevention(self):
        skills = detect_skills("Python python PYTHON SQL, sql; python3")
        self.assertEqual(skills, ["Python", "SQL"])
        matched, missing = match_skills("Python SQL", "Python Python SQL SQL Tableau")
        self.assertEqual(matched, ["Python", "SQL"])
        self.assertEqual(missing, ["Tableau"])

    def test_case_and_punctuation_normalization(self):
        matched, missing = match_skills("python! (SQL); POWER-BI", "PYTHON | sql | Power BI")
        self.assertEqual(matched, ["Power BI", "Python", "SQL"])
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
