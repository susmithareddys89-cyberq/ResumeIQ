# ResumeIQ — AI Training & Intelligent Resume Generation Module: Phase 1 Integration Plan

Status: **Phase 1 complete — awaiting confirmation before Phase 2**
Scope: Independent AI intelligence layer inside the existing ResumeIQ application. No second app, no duplicated frontend, no duplicated database tables, no breaking changes.

---

## 1. Existing project inspection (verified)

### 1.1 Directory structure
```text
ResumeIQ/
├── app.py                          # 667-line Streamlit app, 6 sidebar pages
├── config.py                       # .env loading, DATABASE_URL, Gemini, 70/30 weights
├── requirements.txt                # streamlit, pdfplumber, scikit-learn, pandas,
│                                   # numpy, SQLAlchemy, psycopg, reportlab,
│                                   # python-docx, plotly, google-genai
├── .streamlit/config.toml          # dark base theme, no email prompt/telemetry
├── assets/style.css                # dark navy/emerald dashboard design system
├── backend/
│   ├── ai_suggestions.py           # Gemini + rule-based fallback suggestions
│   ├── chat_assistant.py           # session-only grounded chat
│   ├── dashboard_analytics.py      # timeline, signals, gaps, bullet feedback, ATS checks
│   ├── job_descriptions.py         # 8 built-in example JDs
│   ├── pdf_extractor.py            # pdfplumber extraction, diagnostics, validation
│   ├── report_generator.py         # ReportLab annotated analysis PDF
│   ├── resume_builder.py           # truthful tailored draft + PDF/DOCX export
│   ├── resume_builder_ui.py        # session-only editable draft UI
│   ├── scoring_engine.py           # 70/30 final score orchestration
│   ├── similarity_engine.py        # TF-IDF cosine similarity
│   ├── skill_matcher.py            # 88 canonical skills + word-boundary regex
│   ├── text_preprocessor.py        # Unicode/case/punctuation normalization
│   └── ui_components.py            # sidebar, cards, Plotly charts, summary actions
├── database/
│   ├── connection.py               # SQLAlchemy 2.0 engine/session, init_db()
│   ├── models.py                   # 4 ORM classes
│   └── operations.py               # save/get/all/delete_analysis
└── tests/                          # 51 passing unit + live PostgreSQL + AppTest tests
```

### 1.2 PostgreSQL schema (live inspection)
Database `ResumeIQ` contains exactly 4 tables:

| Table | Columns | Relationship |
|---|---|---|
| `analyses` | `id` PK, `resume_filename`, `job_description`, `extracted_resume_text`, `match_score`, `skill_coverage`, `text_similarity`, `created_at` | parent |
| `matched_skills` | `id` PK, `analysis_id` FK → `analyses.id` ON DELETE CASCADE, `skill_name` | child |
| `missing_skills` | `id` PK, `analysis_id` FK → `analyses.id` ON DELETE CASCADE, `skill_name` | child |
| `suggestions` | `id` PK, `analysis_id` FK → `analyses.id` ON DELETE CASCADE, `suggestion_text` | child |

Current row counts (at Phase 1): 10 analyses, 35 matched skills, 46 missing skills, 42 suggestions.

**Missing profile data:** There are no user/profile tables, no authentication, no `user_id` columns, and no structured education, work experience, internship, project, certification, GitHub, LinkedIn, or career-objective fields. The only persisted profile-like information is `analyses.extracted_resume_text` (free text) and `analyses.resume_filename`.

### 1.3 Existing resume generation functionality
`backend/resume_builder.py` + `backend/resume_builder_ui.py` already provide:
- `parse_resume_details(raw_lines, resume_text)` → verbatim selectable `ResumeDetail` lines.
- `extract_contact_fields`, `find_missing_info`, `choose_section_order(job_description)`.
- `build_template_draft(...)` → fact-bound template draft, `[Add details]` for missing critical fields.
- `is_draft_fact_bound(draft, allowed_text, missing_skills)` → rejects invented years, percentages, and missing skills.
- `generate_resume_draft(...)` → Gemini tailoring with fact-boundary fallback to template.
- `render_draft_pdf`, `render_draft_docx`, `safe_resume_filename` → edited draft exports.
- Session-only UI (checkboxes, optional user-detail fields, editable `st.text_area`, PDF/DOCX downloads), cleared by `clear_resume_builder()` on reset/new analysis/delete.

### 1.4 Reusable components and integration points
| Capability | Reuse |
|---|---|
| Normalization | `backend/text_preprocessor.preprocess_text` |
| Skill taxonomy & regex | `backend/skill_matcher.SKILLS_DICTIONARY`, `build_skill_pattern`, `detect_skills`, `match_skills` |
| Similarity | `backend/similarity_engine.calculate_text_similarity` |
| Transparent 70/30 scoring | `backend/scoring_engine.analyze_resume` |
| Related skills / skill gaps | `backend/dashboard_analytics.RELATED_SKILLS`, `classify_skill_gaps` |
| Experience timeline | `backend/dashboard_analytics.extract_experience_timeline` |
| ATS formatting checks | `backend/dashboard_analytics.evaluate_ats_checks`, `backend/pdf_extractor.extract_pdf_diagnostics` |
| Bullet polishing | `backend/dashboard_analytics.build_bullet_feedback` |
| Optional Gemini | `config.get_gemini_api_key()`, `get_gemini_model()`, `GEMINI_MAX_CHARS` |
| Example job descriptions | `backend/job_descriptions.JOB_DESCRIPTIONS`, `find_example_description` |
| UI design system | `backend/ui_components.*`, `assets/style.css`, `.streamlit/config.toml` |
| PDF/DOCX download | `backend/resume_builder.render_draft_pdf`, `render_draft_docx` |

### 1.5 Dependency audit (Python 3.12, Windows)
Installed: `scikit-learn`, `pandas`, `numpy`, `scipy`, `joblib`, `pdfplumber`, `reportlab`, `python-docx`, `plotly`, `google-genai`, `streamlit`.
Not installed: `spacy`, `sentence-transformers`, `transformers`, `torch`, `datasets`, `kaggle`.
Decision: build the core AI engine on installed libraries with optional lazy imports for heavy NLP packages. Do not install ~2 GB of PyTorch/transformers without explicit approval.

---

## 2. AI module architecture

The `ai_engine/` package is a pure-Python service layer with no Streamlit imports and clear dataclass I/O contracts in `ai_engine/schemas.py`. Streamlit code stays in thin adapters under `backend/`.

```text
ai_engine/
├── __init__.py                 # public API exports
├── schemas.py                  # UserProfile, EducationItem, ExperienceItem,
│                               #   ProjectItem, JobRequirements, SkillGapAnalysis,
│                               #   ClassificationResult, GeneratedResume, ATSReport
├── preprocessing.py            # clean, tokenize, dedupe, standardize skills
├── resume_parser.py            # parse profile sections from text or structured input
├── job_analyzer.py             # required/preferred skills, experience, education,
│                               #   responsibilities, keywords, industry terms
├── skill_extractor.py          # taxonomy + regex + optional spaCy NER
├── resume_classifier.py        # 10-role classifier (trained model + evidence fallback)
├── skill_matcher.py            # TF-IDF + cosine + optional semantic + taxonomy mapping
├── recommendation_engine.py    # skill gaps, confirm-needed skills, learning topics
├── resume_generator.py         # role-aware ordering/emphasis, truthful bullet polishing,
│                               #   multi-role versions (delegates export to resume_builder)
├── ats_scorer.py               # separate transparent weighted ATS evaluation
├── model_evaluation.py         # accuracy, precision, recall, F1 + versioned reports
├── datasets/
│   ├── prepare.py              # ingestion, cleaning, splitting
│   ├── sources.md              # source, licence, consent, preprocessing log
│   ├── raw/                    # git-ignored
│   └── processed/              # git-ignored
├── models/                     # versioned joblib artifacts + metrics JSON (git-ignored)
└── training/
    └── train_classifier.py     # real supervised training + evaluation
```

### 2.1 Data flow
1. **Profile source:** existing `analyses.extracted_resume_text` (selected analysis by `analysis_id`) + optional user-entered structured fields in the current session. `resume_parser.py` produces a `UserProfile` containing only verified facts.
2. **Job source:** pasted/uploaded JD text or `backend/job_descriptions.JOB_DESCRIPTIONS` example. `job_analyzer.py` produces `JobRequirements`.
3. **Classification & matching:** `resume_classifier.classify(profile, jd)` → `ClassificationResult` (10 target roles + confidence/evidence); `skill_matcher.match(profile, requirements)` → matched, missing, related, confirmation-needed skills + match percentage.
4. **Generation:** `resume_generator.generate(profile, requirements, role, template, experience_level)` → `GeneratedResume` with section-level provenance; multi-role generation reuses the same verified `UserProfile` and varies emphasis/order/wording only.
5. **ATS & gaps:** `ats_scorer.evaluate(draft, requirements, profile)` → transparent 0–100 score + section analysis + warnings; `recommendation_engine.analyze(...)` → learning topics and confirm-needed items.
6. **UI:** `backend/ai_generator_ui.py` renders the AI Resume Generator and AI Analysis Dashboard using existing dark cards/Plotly helpers and `resume_builder` PDF/DOCX exports. Optional feedback is explicit-consent only.

### 2.2 Truthfulness invariant
No service may introduce an unverified skill, employer, job title, degree, institution, date, certification, achievement, metric, or project result. Every generated line must be traceable to `UserProfile` verified facts; otherwise it is omitted or marked `[Add details]`. Missing information is asked for or left out — never invented.

---

## 3. New files (planned)

| Phase | File | Purpose |
|---|---|---|
| 1 | `ai_engine/INTEGRATION_PLAN.md` | This document |
| 2 | `ai_engine/datasets/prepare.py`, `ai_engine/datasets/sources.md`, `.gitignore` updates | Public dataset pipeline + licence/consent docs |
| 3 | `ai_engine/schemas.py`, `ai_engine/preprocessing.py`, `ai_engine/resume_parser.py`, `ai_engine/skill_extractor.py` | Profile understanding contracts + extraction |
| 4 | `ai_engine/job_analyzer.py` | JD understanding |
| 5 | `ai_engine/resume_classifier.py`, `ai_engine/skill_matcher.py`, `ai_engine/training/train_classifier.py`, `ai_engine/model_evaluation.py` | Classification, semantic matching, training, metrics |
| 6 | `ai_engine/resume_generator.py` | Personalized + multi-role generation |
| 7 | `ai_engine/ats_scorer.py` | Transparent ATS scoring |
| 8 | `ai_engine/recommendation_engine.py` | Skill gap + learning recommendations |
| 9 | `ai_engine/__init__.py`, `backend/ai_generator_ui.py`, `tests/test_ai_engine.py`, `tests/test_ai_integration.py` | Package API, Streamlit adapter, tests |

## 4. Existing files to modify (minimal)

| File | Change |
|---|---|
| `backend/ui_components.py` | Add `AI Generator` and `AI Dashboard` to `NAV_ITEMS` + `_ICON_PATHS` only. |
| `app.py` | Dispatch 2 new pages; add AI keys to `SESSION_RESET_KEYS`, `clear_chat_context()`, `reset_app()`; add "Generate with AI Engine" entry in `render_results()` and Dashboard actions. |
| `database/models.py`, `database/operations.py` | **Only if** opt-in persistence is approved in Phase 9 (see §5). |
| `requirements.txt` | Add optional NLP extras only if approved. |
| `README.md` | Document AI engine, dataset licences, training scripts, ATS formula. |
| `.gitignore` | Ignore `ai_engine/datasets/raw/`, `ai_engine/datasets/processed/`, `ai_engine/models/*.joblib`, `kaggle.json`. |

## 5. Database change decision (Phase 9 gate)

- **Default (recommended, zero schema change):** no new tables. Derive the profile from existing `analyses.extracted_resume_text` + session inputs; key runs to `analyses.id`; drafts and feedback remain in session state unless consent is given. This avoids duplicating profile/skills/projects/education/experience records and avoids inventing user IDs.
- **Optional opt-in persistence (only on your explicit approval):** genuinely new tables linked by FK to `analyses.id` — `ai_model_versions`, `ai_training_datasets`, `resume_generation_history`, `job_matching_results`, `ats_analysis_results`, `user_generation_feedback`, plus `user_profiles` if saved structured profiles are required. Feedback is consent-gated and never auto-trained on private data.

## 6. Dataset preparation strategy

Independent pipeline `ai_engine/datasets/prepare.py`, raw and processed stored separately under `ai_engine/datasets/{raw,processed}` (git-ignored); `sources.md` records provider, URL, licence, download date, fields used, and preprocessing steps.

| Source | Licence / access | Planned tasks |
|---|---|---|
| Kaggle public resume/JD datasets | Dataset-specific licence; requires `kaggle.json`; verified before use | Resume classification, JD classification, matching pairs |
| Hugging Face public datasets | Dataset card licence; no auth for public sets | Skills extraction, role identification |
| O*NET (US DOL) | Public domain | Occupation/skills taxonomy, role labels, standardization |
| ESCO (EU) | CC BY 4.0 | Multilingual skill taxonomy, related/related skills mapping |

Pipeline steps: text normalization (`preprocess_text`), missing-value handling, exact + near-duplicate removal, tokenization, skill standardization (curated dictionary + O*NET/ESCO aliases), label encoding with saved label maps, stratified train/validation/test split (70/15/15), processed CSV/JSONL output.
**Consent rule:** private user resumes from `analyses` are never included in training datasets without explicit opt-in consent.

## 7. Model training strategy

- **Core supervised model (implemented with installed scikit-learn):** TF-IDF (word 1–2 grams, sublinear TF) + `LinearSVC` / `LogisticRegression` for the 10 required job categories (Data Analyst, Data Scientist, AI Engineer, Machine Learning Engineer, Python Developer, Full Stack Developer, Software Developer, Business Analyst, SQL Developer, ETL Developer). Stratified splits; accuracy, macro/weighted precision, recall, F1, and confusion matrix written to `ai_engine/models/metrics_<version>.json`; model and vectorizer serialized with `joblib` and versioned.
- **No fabricated results:** if no legitimate training dataset has been collected, `train_classifier.py` reports that no trained artifact exists; a transparent rule-based classifier using verified title/skill evidence is used as the fallback.
- **Optional semantic/NER upgrades (approval gate):** `sentence-transformers` for semantic skill/JD similarity and `spacy` for experience/education NER; optional `transformers` fine-tuning only when a licensed dataset and compute budget are approved. All optional packages are lazily imported with working fallbacks.
- **LLM enhancement:** Gemini via existing `config.get_gemini_api_key()`, constrained by the same fact-boundary validator used by `backend/resume_builder.py`.

## 8. Integration sequence (confirmation after each phase)

| Phase | Deliverable | Gate |
|---|---|---|
| **1 — Inspection & planning** | `ai_engine/INTEGRATION_PLAN.md` | Confirm architecture + zero-change DB default |
| 2 — Dataset collection & preprocessing | `datasets/prepare.py`, `sources.md`, manifests | Confirm sources/credentials before any download |
| 3 — NLP & resume understanding | `schemas.py`, `preprocessing.py`, `resume_parser.py`, `skill_extractor.py` | Review extracted `UserProfile` contract |
| 4 — JD analysis | `job_analyzer.py` | Review `JobRequirements` output |
| 5 — Classification & matching | `resume_classifier.py`, `skill_matcher.py`, `train_classifier.py`, `model_evaluation.py` | Review metrics (real, not fabricated) |
| 6 — Personalized generation | `resume_generator.py` | Review User A vs User B / multi-role outputs |
| 7 — ATS scoring | `ats_scorer.py` | Confirm transparent formula |
| 8 — Skill gaps & recommendations | `recommendation_engine.py` | Review truthfulness checks |
| 9 — Streamlit + DB integration | `backend/ai_generator_ui.py`, minimal `app.py`/`ui_components.py` edits, DB decision | Confirm persistence choice |
| 10 — Testing & optimization | `tests/test_ai_engine.py`, `tests/test_ai_integration.py`, full 51+ test run | Final sign-off |

---

## 9. Phase 1 verification
- Inspected all 25 source files, live PostgreSQL tables/row counts, installed package versions, and existing Streamlit pages.
- Confirmed 51/51 existing tests pass; live app health `ok`.
- No existing files modified in Phase 1; no dependencies installed; no database schema changed.
