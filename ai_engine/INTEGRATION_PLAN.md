# ResumeIQ — AI Training & Intelligent Resume Generation Module: Phase Status

## Current Phase Status

| Phase | Description | Status |
|---|---|---|
| **1 — Inspection & planning** | Project inspection, architecture analysis, integration planning | ✅ Complete (commit `ea873e3`) |
| **2 — Dataset collection & preprocessing** | Public dataset downloads, cleaning, deduplication, tokenization, standardization, stratification, manifest generation | ✅ Complete (commit `022ce96`) |
| **3 — NLP & resume understanding** | `ai_engine/schemas.py`, `ai_engine/preprocessing.py`, `ai_engine/job_analyzer.py`, `ai_engine/skill_extractor.py`, unit tests | ✅ Complete (all 63 tests pass) |
| **4 — Streamlit + backend integration** | `backend/ai_generator_ui.py`, `app.py` dispatch, `ui_components.py` nav updates, DB decision | 🟢 In progress |
| **5 — Testing & optimization** | Full test suite, live app verification, final sign-off | ⏳ Pending |

## Phase 3: NLP & Resume Understanding Engine (completed)

### New files (Phase 3)
| File | Purpose |
|---|---|
| `ai_engine/schemas.py` | Dataclass contracts: `UserProfile`, `JobRequirements`, `SkillGapAnalysis`, `ClassificationResult`, `GeneratedResume`, `ATSReport` |
| `ai_engine/preprocessing.py` | Shared cleaning/tokenization/dedupe/skill-standardization (reuses `backend.text_preprocessor`, `backend.skill_matcher`) |
| `ai_engine/job_analyzer.py` | Extracts structured job requirements from JD text with strict truthfulness — only evidenced facts emitted |
| `ai_engine/skill_extractor.py` | Curated taxonomy matching + profile-skill extraction + gap computation (`compute_skill_gap`) |
| `tests/test_ai_datasets.py` | 12 unit tests (text cleaning, tokenization, skill std., dedup, label encoding, stratified split, role mapping, privacy guards, parsing/writing) |

### Key design decisions (Phase 3)
- **Zero-schema-change default**: `UserProfile` is derived from `analyses.extracted_resume_text` + session inputs; no new database tables.
- **Truthfulness invariant**: Every generated line is traceable to verified `UserProfile` facts; missing fields → `[Add details]` or omitted.
- **Institutional-grade datasets only**: O*NET 31.1 (public domain), Hugging Face `resume_seven_class` (Apache-2.0), `resume_job-descriptions` (MIT). Private user resumes never used for training.
- **Installed-library-first**: All Phase 3 submodules run on `scikit-learn`, `pandas`, `numpy`, `scipy`, `joblib`. Optional NLP packages (`spacy`, `sentence-transformers`, `transformers`, `torch`) are lazily imported with graceful fallbacks.
- **Alias map built from `SKILLS_DICTIONARY`**: Word-boundary regex patterns ensure `R` doesn't match `React`, `C` doesn't match `C++`/`C#`.

### Functional verification (Phase 3)
- `analyze_job_description(JD_text)` → `JobRequirements` with `required_skills`, `preferred_skills`, `experience_years`, `education_req`, `responsibilities`, `keywords`
- `standardize_skills(text)` → tuple of canonical skill names from `SKILLS_DICTIONARY`
- `extract_skills_from_profile(profile)` → set of canonical skills verified in a `UserProfile`
- `compute_skill_gap(profile, requirements)` → `SkillGapAnalysis` with `matched`, `missing`, `related`, `confirmation_needed`, `match_percentage`
- All functions produce deterministic, reproducible results
- All 63 tests pass (51 existing + 12 new)

## Phase 4: Streamlit + Backend Integration (in progress)

### Planned new file
- `backend/ai_generator_ui.py` — thin Streamlit adapter for the AI Resume Generator & AI Analysis Dashboard

### Existing files to modify
| File | Change |
|---|---|
| `backend/ui_components.py` | Add `AI Generator` and `AI Dashboard` to `NAV_ITEMS` + `_ICON_PATHS` only. |
| `app.py` | Dispatch 2 new pages; add AI keys to `SESSION_RESET_KEYS`, `clear_chat_context()`, `reset_app()`; add "Generate with AI Engine" entry in `render_results()` and Dashboard actions. |
| `database/models.py`, `database/operations.py` | **Only if** opt-in persistence is approved (zero-schema-change default). |
| `requirements.txt` | No changes needed (all required pkgs already installed). |
| `README.md` | Document AI engine, dataset licences, training scripts, ATS formula. |

### Integration sequence (Phase 4)
1. **Add AI nav items** to `backend/ui_components.py` (`NAV_ITEMS`, `_ICON_PATHS`).
2. **Add AI page dispatch** in `app.py` — new active page values `"AI Generator"` and `"AI Dashboard"`.
3. **Add AI session keys** to `SESSION_RESET_KEYS` and `clear_chat_context()` / `reset_app()` so new analysis/reset clears AI drafts.
4. **Add "Generate with AI Engine" entry** in `render_results()` (Analysis page) and Dashboard actions.
5. **Render `render_ai_generator()`** in the AI Generator page — form for target role, JD input, profile review, analysis, matching skills, generation, editable draft, PDF/DOCX download.
6. **Render `render_ai_dashboard()`** in the AI Analysis Dashboard page — compatibility score, skills matching, missing keywords, role suitability, generation history.
7. **Test end-to-end**: upload PDF → analysis → AI Generator page → generate draft → download PDF/DOCX → reset clears everything.
8. **Verify live app** `/_stcore/health` → `ok`; all 63 tests pass.

### Truthfulness invariant across the integration
- No bullet, skill, date, employer, certification, achievement, or project result is ever invented.
- Every generated line traces back to `UserProfile` verified facts.
- Missing important information is asked for or left out — never invented.
- ATS scores are transparent weighted heuristics (not commercial ATS scores).

## Next Steps (after Phase 4 confirmation)
- Phase 5: Train resume classification model (sklearn) + evaluate.
- Phase 6: Multi-role resume generation with `[Add details]` placeholders.
- Phase 7: ATS compatibility engine with transparent formula.
- Phase 8: Skill gap analysis & learning recommendations UI.
- Phase 9: User feedback collection & continuous improvement (explicit consent only).
- Phase 10: Final testing, optimization, and deployment.
