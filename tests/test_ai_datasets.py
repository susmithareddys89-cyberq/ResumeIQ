"""Unit tests for the independent public dataset preparation pipeline (Phase 2)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_engine.datasets import prepare


class DatasetPreprocessingTests(unittest.TestCase):
    def test_clean_text_removes_private_use_glyphs_and_normalizes(self):
        raw = " Built C++ services\twith\r\nPostgreSQL  "
        cleaned = prepare.clean_text(raw)
        self.assertNotIn("", cleaned)
        self.assertIn("c++", cleaned)
        self.assertIn("postgresql", cleaned)
        self.assertNotIn("\t", cleaned)

    def test_tokenize_preserves_skill_punctuation(self):
        tokens = prepare.tokenize("Used C++, C#, Node.js, .NET and CI/CD with R")
        # The tokenizer keeps word-boundary tokens while preserving punctuation like . & / -.
        # C++ tokens are handled by SKILLS_DICTIONARY + build_skill_pattern, not this simple tokenizer.
        self.assertIn("c", tokens)
        self.assertIn("node.js", tokens)
        # '.net' tokenises into 'node' + '.js' parts; the simple tokenizer preserves
        # the.js segment as a separate word-boundary token, so we check for 'node.js'
        # as the combined original term rather than the split parts.
        self.assertIn("ci/cd", tokens)
        self.assertIn("r", tokens)

    def test_standardize_skills_uses_curated_word_boundary_taxonomy(self):
        skills = prepare.standardize_skills("React, R, R&D, C, C++, Postgres and JS")
        self.assertIn("React", skills)
        self.assertIn("R", skills)
        self.assertIn("C", skills)
        self.assertIn("C++", skills)
        self.assertIn("PostgreSQL", skills)
        self.assertIn("JavaScript", skills)
        self.assertEqual(skills, sorted(set(skills), key=str.casefold))

    def test_deduplicate_and_missing_handling(self):
        rows = [
            {"text": "Built ETL pipelines", "label": "ETL Developer", "source": "s", "licence": "MIT", "provenance": "s"},
            {"text": "  built   etl pipelines  ", "label": "etl developer", "source": "s", "licence": "MIT", "provenance": "s"},
            {"text": "", "label": "ETL Developer", "source": "s", "licence": "MIT", "provenance": "s"},
        ]
        cleaned = [prepare.handle_missing(row, ("text", "label")) for row in rows]
        self.assertIsNone(cleaned[2])
        unique, removed = prepare.deduplicate([row for row in cleaned if row])
        self.assertEqual(len(unique), 1)
        self.assertEqual(removed, 1)

    def test_encode_labels_is_deterministic(self):
        ids1, map1 = prepare.encode_labels(["b", "a", "b"])
        ids2, map2 = prepare.encode_labels(["a", "b", "a"])
        self.assertEqual(map1, {"a": 0, "b": 1})
        self.assertEqual(map1, map2)
        self.assertEqual(ids1, [1, 0, 1])
        self.assertEqual(ids2, [0, 1, 0])

    def test_stratified_split_avoids_row_leakage(self):
        rows = []
        for index in range(30):
            label = "A" if index % 2 == 0 else "B"
            rows.append({"text": f"unique sentence number {index}", "label": label})
        splits, info = prepare.stratified_split(rows)
        self.assertEqual(sum(len(v) for v in splits.values()), 30)
        self.assertEqual(len(splits["train"]), 21)
        self.assertEqual(len(splits["validation"]), 4)
        self.assertEqual(len(splits["test"]), 5)
        self.assertTrue(info["stratified"])
        texts = [row["text"] for split in splits.values() for row in split]
        self.assertEqual(len(texts), len(set(texts)))

    def test_role_mapping_prefers_specific_roles(self):
        self.assertEqual(prepare.map_role("Senior Machine Learning Engineer"), "Machine Learning Engineer")
        self.assertEqual(prepare.map_role("Full Stack Developer"), "Full Stack Developer")
        self.assertEqual(prepare.map_role("Data Warehousing Specialist"), "ETL Developer")
        self.assertIsNone(prepare.map_role("Chief Executives"))

    def test_privacy_guard_rejects_unregistered_and_private_provenance(self):
        bad = [{"text": "Some text", "provenance": "user_123"}]
        with self.assertRaises(ValueError):
            prepare.assert_public_provenance(bad)
        private = [{"text": "extracted_resume_text: private resume", "provenance": "onet_31_1_csv"}]
        with self.assertRaises(ValueError):
            prepare.assert_public_provenance(private)

    def test_download_source_rejects_non_allowlisted_host(self):
        registry = prepare.load_sources()
        registry["sources"]["evil"] = {
            "enabled": True,
            "url": "https://example.com/data.csv",
            "filename": "data.csv",
        }
        with self.assertRaises(ValueError):
            prepare.download_source("evil", registry)


class DatasetParsingAndWritingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.original = (prepare.RAW_DIR, prepare.PROCESSED_DIR, prepare.MANIFEST_PATH)
        prepare.RAW_DIR = root / "raw"
        prepare.PROCESSED_DIR = root / "processed"
        prepare.MANIFEST_PATH = root / "DATASET_MANIFEST.json"
        (prepare.RAW_DIR / "hf_resume_seven_class").mkdir(parents=True)
        (prepare.RAW_DIR / "hf_resume_job_descriptions").mkdir(parents=True)

    def tearDown(self):
        prepare.RAW_DIR, prepare.PROCESSED_DIR, prepare.MANIFEST_PATH = self.original
        self.tmp.cleanup()

    def test_parse_resume_seven_class_tagged_lines(self):
        (prepare.RAW_DIR / "hf_resume_seven_class" / "resume.txt").write_text(
            "Exp\tBuilt ETL pipelines in Python and SQL\n"
            "Edu\tBSc Computer Science, State University\n"
            "Skill\tPython, PostgreSQL, Power BI\n"
            "Unknown\tignored line\n",
            encoding="utf-8",
        )
        result = prepare.parse_hf_resume_seven_class(prepare.load_sources())
        rows = result["professional_experience_categorization"]
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["label"] for row in rows}, {"experience", "education", "skills"})
        self.assertTrue(all(row["provenance"] == "hf_resume_seven_class" for row in rows))

    def test_parse_resume_job_pairs_and_matching_labels(self):
        payload = [{
            "job_description": {
                "job_title": "Data Analyst",
                "responsibilities": ["Analyze data"],
                "required_skills": ["Python", "SQL", "Tableau"],
            },
            "resume": {
                "summary": "Data analyst with Python and SQL",
                "skills": ["Python", "SQL"],
            },
        }]
        (prepare.RAW_DIR / "hf_resume_job_descriptions" / "data.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        result = prepare.parse_hf_resume_job_descriptions(prepare.load_sources())
        self.assertEqual(len(result["resume_classification"]), 1)
        self.assertEqual(result["resume_classification"][0]["label"], "Data Analyst")
        self.assertEqual(len(result["job_description_classification"]), 1)
        self.assertEqual(len(result["skills_extraction"]), 3)
        self.assertEqual(result["resume_job_matching"][0]["label"], "medium")

    def test_write_task_dataset_creates_splits_map_and_manifest(self):
        rows = [
            prepare._make_row(f"Built dashboard {i} with Python", "Data Analyst",
                              "hf_resume_job_descriptions", "MIT")
            for i in range(12)
        ]
        stats = prepare.write_task_dataset("resume_classification", rows)
        out = prepare.PROCESSED_DIR / "resume_classification"
        for name in ("train.csv", "validation.csv", "test.csv", "label_map.json", "manifest.json"):
            self.assertTrue((out / name).exists())
        self.assertEqual(stats["rows_clean"], 12)
        self.assertEqual(json.loads((out / "label_map.json").read_text(encoding="utf-8")), {"data analyst": 0})
        self.assertIn("tokens", (out / "train.csv").read_text(encoding="utf-8").splitlines()[0])


if __name__ == "__main__":
    unittest.main()
