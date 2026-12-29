"""Tests for PostgreSQL models, connection configuration, and CRUD operations."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from sqlalchemy import inspect

from database.connection import DatabaseConfigError, get_engine, init_db, reset_engine
from database.models import Analysis, Base, MatchedSkill, MissingSkill, Suggestion
from database.operations import delete_analysis, get_all_analyses, get_analysis, save_analysis

# Set RUN_PG_TESTS=1 and DATABASE_URL to run the live PostgreSQL integration tests.
RUN_PG_TESTS = os.environ.get("RUN_PG_TESTS") == "1" and bool(os.environ.get("DATABASE_URL"))


class SchemaAndConfigTests(unittest.TestCase):
    def test_table_names_and_columns(self):
        self.assertEqual(
            set(Base.metadata.tables),
            {"analyses", "matched_skills", "missing_skills", "suggestions"},
        )
        self.assertEqual(
            [c.name for c in Analysis.__table__.columns],
            [
                "id", "resume_filename", "job_description", "extracted_resume_text",
                "match_score", "skill_coverage", "text_similarity", "created_at",
            ],
        )
        self.assertEqual(
            [c.name for c in MatchedSkill.__table__.columns], ["id", "analysis_id", "skill_name"]
        )
        self.assertEqual(
            [c.name for c in MissingSkill.__table__.columns], ["id", "analysis_id", "skill_name"]
        )
        self.assertEqual(
            [c.name for c in Suggestion.__table__.columns], ["id", "analysis_id", "suggestion_text"]
        )

    def test_foreign_keys_and_cascades(self):
        for model in (MatchedSkill, MissingSkill, Suggestion):
            fks = list(inspect(model.__table__).foreign_keys)
            self.assertEqual(len(fks), 1)
            self.assertEqual(fks[0].target_fullname, "analyses.id")
            self.assertEqual(fks[0].ondelete, "CASCADE")
            self.assertTrue(getattr(Analysis, model.__tablename__).property.cascade.delete)

    def test_missing_database_url_fails_clearly(self):
        reset_engine()
        with mock.patch.dict(os.environ, {"DATABASE_URL": ""}):
            with self.assertRaises(DatabaseConfigError) as ctx:
                get_engine()
        self.assertIn("DATABASE_URL", str(ctx.exception))

    def test_non_postgres_url_rejected(self):
        reset_engine()
        with mock.patch.dict(os.environ, {"DATABASE_URL": "sqlite:///resumeiq.db"}):
            with self.assertRaises(DatabaseConfigError) as ctx:
                get_engine()
        self.assertIn("PostgreSQL", str(ctx.exception))


@unittest.skipUnless(RUN_PG_TESTS, "Set RUN_PG_TESTS=1 and DATABASE_URL to test live PostgreSQL")
class PostgreSQLIntegrationTests(unittest.TestCase):
    def setUp(self):
        reset_engine()
        init_db()

    def tearDown(self):
        reset_engine()

    def test_save_retrieve_and_cascade_delete(self):
        analysis_id = save_analysis(
            resume_filename="pg_test_resume.pdf",
            job_description="Python SQL Tableau",
            extracted_resume_text="python sql pandas",
            match_score=66.67,
            skill_coverage=66.67,
            text_similarity=66.67,
            matched_skills=["Python", "SQL"],
            missing_skills=["Tableau"],
            suggestions=["Add relevant Tableau experience if you genuinely have it."],
        )
        try:
            saved = get_analysis(analysis_id)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.resume_filename, "pg_test_resume.pdf")
            self.assertEqual([s.skill_name for s in saved.matched_skills], ["Python", "SQL"])
            self.assertEqual([s.skill_name for s in saved.missing_skills], ["Tableau"])
            self.assertEqual(len(saved.suggestions), 1)
            self.assertIn(analysis_id, [a.id for a in get_all_analyses()])

            self.assertTrue(delete_analysis(analysis_id))
            self.assertIsNone(get_analysis(analysis_id))
            self.assertFalse(delete_analysis(analysis_id))
        finally:
            delete_analysis(analysis_id)


if __name__ == "__main__":
    unittest.main()
