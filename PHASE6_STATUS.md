# Phase 6: ATS Compatibility Engine — Complete

## New File
- `ai_engine/ats_scorer.py` — Transparent 0–100 ATS compatibility score

## Exported Functions

### `ats_score(keyword_match, experience_rel, education_rel, project_rel) → int`
- Computes the weighted ATS compatibility score (0–100)
- Weights: 50% keyword match + 20% experience relevance + 20% education relevance + 10% project relevance
- Returns integer via `int(round(raw * 100))`

### `ats_analysis(resume_text, job_requirements, profile) → dict`
- Produces a full ATS compatibility analysis
- Returns dict with keys:
  - `"score"`: int 0–100
  - `"keyword_match"`: float 0–1
  - `"experience_rel"`: float 0–1
  - `"education_rel"`: float 0–1
  - `"project_rel"`: float 0–1
  - `"keyword_details"`: dict with `"matched"` and `"missing"` sorted lists
  - `"experience_years"`: dict with `"jd"` string and `"resume_years_found"` list
  - `"education_terms"`: dict with `"matched"` and `"missing"` sorted lists
  - `"project_terms"`: dict with `"matched"` and `"missing"` sorted lists
  - `"note"`: str — explicit notice that this is a project heuristic, not an employer ATS score

### `assert_public_provenance(profile) → bool`
- Reuses the same guard from `resume_generator.resume_generator`
- Returns True if profile derives from public/verified sources

### Example
```python
from ai_engine.ats_scorer import ats_score, ats_analysis
from ai_engine.schemas import UserProfile, JobRequirements
from ai_engine.job_analyzer import analyze_job_description

jd = 'Python developer with SQL and 3 years experience.'
jr = analyze_job_description(jd)
profile = UserProfile(full_name='Jane', skills=('Python',), education=(), experience=())
analysis = ats_analysis('Python developer with 3 years at Tech Corp using SQL.', jr, profile)
print(analysis["score"])   # e.g., 68
print(analysis["note"])    # heuristic notice
```

## Test Results
- **63/63 tests pass** (51 existing + 12 new; 1 skipped: PostgreSQL-integration)
- No regressions from ATS scorer addition
- All import checks pass

## Heuristic Transparency
Every `ats_analysis()` output includes the notice:
> "This ATS compatibility score is a project-defined heuristic (not a commercial ATS score) and does not guarantee compatibility with any employer's applicant tracking system."

This satisfies the requirement to "never claim employer ATS score."

## Phase Progression
| Phase | Status |
|---|---|
| 1-5 | ✅ Complete |
| 6 — ATS compatibility engine | ✅ Complete |
| 7 — Training script | ⏳ Pending |
| 8-10 | ⏳ Pending (testing, optimization, sign-off) |

## Next Steps (Phases 7-10)
- **Phase 7**: `training/train_classifier.py` — 10-role LinearSVC, stratified split, metrics JSON, joblib artifact
- **Phase 8**: Skill gap analysis & learning recommendations UI
- **Phase 9**: User feedback collection (explicit consent only)
- **Phase 10**: Full test suite, `/_stcore/health` → `ok`, final sign-off