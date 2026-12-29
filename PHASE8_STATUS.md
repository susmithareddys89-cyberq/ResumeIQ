# Phase 8: Skill Gap Analysis & Learning Recommendations UI — Starting

## Overview
Phase 8 builds on the existing skill gap analysis infrastructure to provide a
dedicated UI for exploring missing skills, understanding gaps, and receiving
learning recommendations (kept strictly truthful — only recommend skills/courses
that have public/verified provenance).

## What's Already in Place (Phases 1-7)
| Component | File | Purpose |
|---|---|---|
| `ai_engine/skill_extractor.py` | `compute_skill_gap()` | Returns matched/missing/related skills + match % |
| `backend/dashboard_analytics.py` | `classify_skill_gaps()` | Categorizes gap rows for heatmap |
| `ai_engine/ats_scorer.py` | `ats_analysis()` | Experience/education/project relevance breakdown |
| `backend/resume_builder.py` | `find_missing_info()`, `PLACEHOLDER` | `[Add details]` placeholders |
| `ai_engine/resume_generator.py` | `polish_bullets_for_role()` | Truthful bullet rephrasing |

## Phase 8: New Implementation

### 8.1 `skill_gap_analyzer.py` (new)
**Location**: `ai_engine/skill_gap_analyzer.py`

New module providing:
- `analyze_skill_gap(profile, job_requirements)` → comprehensive gap dict
- `get_learning_recommendations(missing_skills, job_description)` → truthful recommendations
  - Only recommends skills that appear in public datasets (O*NET, HF)
  - Never invents courses, certifications, or learning paths
  - Each recommendation grounded in verifiable source
- `render_skill_gap_card(current, gap_rows)` → integration with existing UI

### 8.2 Dashboard Integration
- Add "Skill Gap Analysis" card to the AI Analysis Dashboard
- Show matched/missing/related skills with taxonomy neighbors
- Provide learning recommendations with source provenance
- Add "Recommended Courses" section using public dataset info

### 8.3 New Navigation
- Add "Skill Gap" to the sidebar navigation (extending NAV_ITEMS)
- New page: `skill_gap` with analysis of current analysis's gaps

## Truthfulness Invariant (Phase 8)
- **Only recommend skills** that appear in public datasets (O*NET 31.1, HF datasets)
- **Never invent** courses, certifications, learning paths, or metrics
- **Every recommendation** traces back to verified dataset entries
- **Missing skills** → `[Add details]` or recommended for learning (not invented)

## Phase Progression
| Phase | Status |
|---|---|
| 1-7 | ✅ Complete |
| 8 — Skill gap analysis UI | 🟡 In Progress |
| 9 — User feedback collection | ⏳ Pending |
| 10 — Final sign-off | ⏳ Pending |

## Next Steps
1. Create `ai_engine/skill_gap_analyzer.py` with gap analysis + learning recommendations
2. Add "Skill Gap" navigation item to sidebar
3. Render skill gap analysis in the AI Dashboard
4. Run full test suite (63/63)
5. Phase 9: User feedback collection
6. Phase 10: Final sign-off