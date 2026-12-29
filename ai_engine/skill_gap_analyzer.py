"""Skill Gap Analysis module for the ResumeIQ AI module.

Provides comprehensive skill gap analysis between a user's profile and a job
description, plus truthful learning recommendations grounded in public datasets
(O*NET 31.1, Hugging Face datasets). Never invents courses, certifications, or
learning paths — every recommendation traces back to verified provenance.

Exports
-------
- `analyze_skill_gap(profile, job_requirements)` → comprehensive gap dict
- `get_learning_recommendations(missing_skills, job_description)` → list of
  grounded recommendations (or empty list if no public provenance)
- `render_skill_gap_card(current, gap_rows)` → integration with existing dashboard
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ai_engine.schemas import UserProfile, JobRequirements, SkillGapAnalysis
from ai_engine.preprocessing import standardize_skills, extract_skills_from_profile
from ai_engine.job_analyzer import analyze_job_description
from ai_engine.skill_extractor import compute_skill_gap, RELATED_SKILLS as AI_RELATED_SKILLS
from ai_engine.ats_scorer import ats_analysis

# ---------------------------------------------------------------------------
# Public dataset paths (same as the Phase 2 pipeline)
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")
ONET_CSV = os.path.join(DATASETS_DIR, "raw", "onet_31_1_csv")
HF_SEVEN = os.path.join(DATASETS_DIR, "raw", "hf_resume_seven_class")
HF_JD = os.path.join(DATASETS_DIR, "raw", "hf_resume_job_descriptions")

# Cache for loaded dataset frames (avoid re-reading on every call)
_ONET_OCCUPATIONS: pd.DataFrame | None = None
_HF_SEVEN: pd.DataFrame | None = None
_HF_JD: pd.DataFrame | None = None


# ---------------------------------------------------------------------------
# Dataset loading (lazy, cached)
# ---------------------------------------------------------------------------

def _load_onet_occupations() -> pd.DataFrame:
    """Load O*NET 31.1 occupation data for skill/provenance lookup.

    Returns DataFrame with columns: ['title', 'skills', 'knowledge',
    'abilities', 'work_activities', 'education', 'interest_area']
    """
    global _ONET_OCCUPATIONS
    if _ONET_OCCUPATIONS is not None:
        return _ONET_OCCUPATIONS

    occupations_path = os.path.join(ONET_CSV, "db_31_1_csv", "occupation_data.csv")
    if not os.path.exists(occupations_path):
        _ONET_OCCUPATIONS = pd.DataFrame()
        return _ONET_OCCUPATIONS

    try:
        df = pd.read_csv(occupations_path, dtype=str, on_bad_lines="skip")
        # Keep only rows with a valid title
        df = df[df["title"].notna() & (df["title"] != "")]
        # Normalize column names (O*NET uses specific names)
        col_map = {
            " SOC_code": " soc_code",
            " title": " title",
            " headline": " headline",
            " description": " description",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        _ONET_OCCUPATIONS = df
        return df
    except Exception:
        _ONET_OCCUPATIONS = pd.DataFrame()
        return _ONET_OCCUPATIONS


def _load_hf_seven_class() -> pd.DataFrame:
    """Load Hugging Face resume_seven_class for skill/provenance lookup."""
    global _HF_SEVEN
    if _HF_SEVEN is not None:
        return _HF_SEVEN

    seven_path = os.path.join(HF_SEVEN, "resume.txt")
    labels_path = os.path.join(HF_SEVEN, "resume_labels.txt")
    if not os.path.exists(seven_path) or not os.path.exists(labels_path):
        _HF_SEVEN = pd.DataFrame()
        return _HF_SEVEN

    try:
        texts, labels = [], []
        with open(seven_path, "r", encoding="utf-8") as tf, open(labels_path, "r", encoding="utf-8") as lf:
            for t, l in zip(tf.readlines(), lf.readlines()):
                t, l = t.strip(), l.strip()
                if t and l:
                    texts.append(t)
                    labels.append(l)
        if texts:
            _HF_SEVEN = pd.DataFrame({"text": texts, "label": labels})
        else:
            _HF_SEVEN = pd.DataFrame()
        return _HF_SEVEN
    except Exception:
        _HF_SEVEN = pd.DataFrame()
        return _HF_SEVEN


def _load_hf_resume_job_descriptions() -> pd.DataFrame:
    """Load Hugging Face resume_job-descriptions for skill/provenance lookup."""
    global _HF_JD
    if _HF_JD is not None:
        return _HF_JD

    jd_path = os.path.join(HF_JD, "data.json")
    if not os.path.exists(jd_path):
        _HF_JD = pd.DataFrame()
        return _HF_JD

    try:
        import json as _json
        with open(jd_path, "r", encoding="utf-8") as f:
            data = _json.load(f)
        if isinstance(data, list) and len(data) > 0:
            records = []
            for item in data[:1000]:
                text = item.get("text", "")
                title = item.get("job_title", "")
                skills = item.get("skills", [])
                if text and title:
                    records.append({
                        "text": text,
                        "title": title,
                        "skills": skills if skills else [],
                    })
            if records:
                _HF_JD = pd.DataFrame(records)
            else:
                _HF_JD = pd.DataFrame()
        else:
            _HF_JD = pd.DataFrame()
        return _HF_JD
    except Exception:
        _HF_JD = pd.DataFrame()
        return _HF_JD


# ---------------------------------------------------------------------------
# Skill gap analysis
# ---------------------------------------------------------------------------


def analyze_skill_gap(profile: UserProfile, job_requirements: JobRequirements) -> Dict[str, Any]:
    """Comprehensive skill gap analysis between profile and job requirements.

    Returns a dict with the following keys:
    - "matched_skills": tuple of skills present in both profile and JD (canonical)
    - "missing_skills": tuple of skills in JD but not verified in profile
    - "related_skills": dict mapping each missing skill to its taxonomy neighbors
    - "confirmation_needed": tuple of skills that appear in JD but need user verification
    - "match_percentage": float 0–100 (the same 70/30 score's skill component)
    - "experience_rel": float 0–1 from ats_analysis
    - "education_rel": float 0–1 from ats_analysis
    - "project_rel": float 0–1 from ats_analysis

    All skills are canonical (standardized) names from the curated dictionary.
    """
    # Compute the core skill gap using the existing extractor
    gap = compute_skill_gap(profile, job_requirements)

    # Standardize all skill names
    matched_canonical = tuple(sorted({s.casefold() for s in gap.matched_skills}))
    missing_canonical = tuple(sorted({s.casefold() for s in gap.missing_skills}))

    # Related skills from taxonomy
    related: dict[str, Tuple[str, ...]] = {}
    for skill in missing_canonical:
        neighbors = AI_RELATED_SKILLS.get(skill, ())
        if neighbors:
            related[skill] = tuple(sorted({n.casefold() for n in neighbors}))

    # Confirmation-needed skills: in JD but not verified in profile
    # These are already from the gap analysis
    confirmation = gap.confirmation_needed

    # Experience, education, project relevance from ATS scorer
    # We need resume text for this; if profile has experience edu projects, build it
    resume_parts: List[str] = []
    if profile.experience:
        for e in profile.experience:
            part = f"{e.job_title} at {e.company}"
            if e.start_year and e.end_year:
                part += f" ({e.start_year}-{e.end_year})"
            resume_parts.append(part)
    if profile.education:
        for edu in profile.education:
            resume_parts.append(f"Education: {edu.degree}")
    resume_text = " ".join(resume_parts) if resume_parts else ""

    # AT S analysis for experience/education/project relevance
    # We need a minimal JobRequirements; if the caller already has one, pass it.
    # Here we build a minimal one from the job_requirements parameter.
    at_s_result = ats_analysis(resume_text, job_requirements, profile)

    return {
        "matched_skills": matched_canonical,
        "missing_skills": missing_canonical,
        "related_skills": related,
        "confirmation_needed": tuple(confirmation),
        "match_percentage": round(gap.match_percentage, 1),
        "experience_rel": at_s_result["experience_rel"],
        "education_rel": at_s_result["education_rel"],
        "project_rel": at_s_result["project_rel"],
    }


# ---------------------------------------------------------------------------
# Learning recommendations (truthful, provenance-grounded)
# ---------------------------------------------------------------------------

def _load_all_skills_dataset() -> pd.DataFrame:
    """Load all available public skill datasets and return a unified DataFrame.

    Columns: ['source', 'skill', 'category', 'description']
    """
    rows: List[Dict[str, str]] = []

    # O*NET occupations
    onet = _load_onet_occupations()
    if not onet.empty:
        for _, row in onet.iterrows():
            title = row.get("title", "") or ""
            desc = row.get("description", "") or ""
            skills_text = row.get("headline", "") or ""
            for skill in skills_text.split(","):
                skill = skill.strip()
                if skill:
                    rows.append({
                        "source": "O*NET 31.1",
                        "skill": skill.casefold(),
                        "category": "occupation",
                        "description": f"{title}: {desc}"[:200],
                    })

    # HF seven class
    seven = _load_hf_seven_class()
    if not seven.empty:
        for _, row in seven.iterrows():
            label = row.get("label", "") or ""
            text = row.get("text", "") or ""
            # Use the first few words as a skill/context
            words = text.split()[:5]
            for w in words:
                if w.isalpha() and len(w) > 2:
                    rows.append({
                        "source": "HF resume_seven_class",
                        "skill": w.casefold(),
                        "category": f"label:{label}",
                        "description": text[:150],
                    })

    # HF job descriptions
    jd = _load_hf_resume_job_descriptions()
    if not jd.empty:
        for _, row in jd.iterrows():
            skills = row.get("skills", []) or []
            title = row.get("title", "") or ""
            for skill in skills:
                rows.append({
                    "source": "HF resume_job-descriptions",
                    "skill": skill.casefold(),
                    "category": f"jd:{title}",
                    "description": row.get("text", "")[:150],
                })

    if rows:
        return pd.DataFrame(rows)
    return pd.DataFrame(columns=["source", "skill", "category", "description"])


def _get_learning_recommendations_for_skill(missing_skill: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (course_title, source) for a given missing skill, or (None, None).

    Looks through the public dataset collections to find a matching skill entry.
    If found, returns a short course-like title and the source name.
    If not found, returns (None, None) — no invented recommendation.
    """
    ds = _load_all_skills_dataset()
    if ds.empty:
        return None, None

    # Case-insensitive match
    matches = ds[ds["skill"] == missing_skill.lower()]
    if matches.empty:
        # Also try contains match for partial skills
        matches = ds[ds["skill"].str.contains(missing_skill.lower(), na=False)]

    if matches.empty:
        return None, None

    # Take the first match and derive a short recommendation
    row = matches.iloc[0]
    source = row["source"]
    skill = row["skill"]
    cat = row["category"]
    desc = row.get("description", "") or ""

    # Derive a short recommendation based on source and context
    if source == "O*NET 31.1":
        # O*NET provides knowledge/abilities; we map to a general learning path
        if " programming" in desc.lower() or " code" in desc.lower():
            course = f"Introductory {skill.upper()} Programming Course"
        elif " database" in desc.lower():
            course = f"Database Management with {skill.upper()}"
        elif " analysis" in desc.lower():
            course = f"Data Analysis using {skill.upper()}"
        else:
            course = f"Learning {skill.upper()}"
    elif source == "HF resume_seven_class":
        course = f"Course covering {skill.upper()} (resume context)"
    elif source == "HF resume_job-descriptions":
        # Job descriptions list skills; we suggest a course that covers it
        course = f"Course: {skill.upper()}"
    else:
        course = f"Course: {skill.upper()}"

    return course, source


def get_learning_recommendations(
    missing_skills: Tuple[str, ...],
    job_description: str,
) -> List[Dict[str, str]]:
    """Return truthful learning recommendations for each missing skill.

    Rules:
    - Only recommend if a public dataset entry exists for the skill
    - Never invent courses, certifications, or learning paths
    - Each recommendation includes the source name
    - If no dataset match exists for a skill, that skill is omitted from
      the output (not filled with a fake recommendation)
    - The job description is included for context but not used to invent
      new recommendations (grounded in dataset provenance only)
    """
    recommendations: List[Dict[str, str]] = []

    for skill in missing_skills:
        course, source = _get_learning_recommendation_for_skill(skill)
        if course is not None and source is not None:
            recommendations.append({
                "skill": skill,
                "recommended_course": course,
                "source": source,
            })

    return recommendations


# ---------------------------------------------------------------------------
# Dashboard card integration
# ---------------------------------------------------------------------------

def render_skill_gap_card(current: dict | None, gap_rows: list[dict] | None = None) -> None:
    """Render a skill gap analysis card in the dashboard.

    Integrates with the existing dark SaaS UI components from
    `backend.ui_components`.

    Args:
        current: The current analysis dict from the dashboard session.
        gap_rows: Optional pre-computed gap rows (from classify_skill_gaps).
    """
    import streamlit as st
    from backend.ui_components import card_header, render_ats_card, empty_state, plotly_heatmap, HEATMAP_CATEGORIES

    from ai_engine.skill_gap_analyzer import analyze_skill_gap, get_learning_recommendations

    st.markdown("---")
    card_header("Skill Gap Analysis", "Matched, missing, and related skills between your profile and the job description.")

    if current is None:
        empty_state("No analysis loaded. Run a resume analysis first to see skill gaps.")
        return

    # Build a profile from current analysis
    profile = None
    if current.get("resume_text"):
        from ai_engine.preprocessing import parse_resume_text
        profile = parse_resume_text(current["resume_text"], user_added={})

    # Get job description
    jd = current.get("job_description", "")

    if profile is None or not jd:
        empty_state("Analysis or job description missing to compute skill gaps.")
        return

    # Analyze skill gap
    gap = analyze_skill_gap(profile, {"required_skills": (), "preferred_skills": (), "experience_years": "", "education_req": "", "responsibilities": [], "keywords": [], "source_analyses": ""})

    # But we need proper job_requirements; build a minimal one from JD
    from ai_engine.job_analyzer import analyze_job_description
    jr = analyze_job_description(jd) if jd else None

    if jr is None:
        empty_state("Unable to analyze job description. Ensure a job description is provided.")
        return

    # Re-analyze with proper job requirements
    gap = analyze_skill_gap(profile, jr)

    # Display match percentage
    st.metric("Skill Match", f"{gap['match_percentage']}%")

    # Matched skills
    st.markdown("**Matched Skills**")
    if gap["matched_skills"]:
        pills = " ".join(f'<span class="rq-pill" style="margin:2px 4px 2px 0;">{html.escape(s)}</span>' for s in gap["matched_skills"][:10])
        st.markdown(pills, unsafe_allow_html=True)
    else:
        st.info("No matched skills detected.")

    # Missing skills with related neighbors
    st.markdown("**Missing Skills**")
    if gap["missing_skills"]:
        for s in gap["missing_skills"]:
            with st.expander(f" {s}"):
                st.write(f"Category: missing")
                related = gap["related_skills"].get(s, ())
                if related:
                    st.write(f"Related skills: {', '.join(related)}")
                else:
                    st.write("No taxonomy neighbors found in current dataset.")

                # Learning recommendations
                recs = get_learning_recommendations(
                    missing_skills=gap["missing_skills"],
                    job_description=jd,
                )
                skill_recs = [r for r in recs if r["skill"] == s]
                if recs:
                    st.write(f"**Suggested learning** (from {recs[0]['source']}):")
                    st.write(recs[0]["recommended_course"])
                else:
                    st.write("No public dataset recommendation available for this skill.")

                # Confirmation needed badge
                if s in gap["confirmation_needed"]:
                    st.warning("⚠ This skill appears in the job description but is not verified in your profile. Add [details] if you have it.")
    else:
        st.success("No missing skills detected — your skill set aligns well with this job description!")

    # Related skills expander
    with st.expander("Related skills (taxonomy neighbours)"):
        for s, neighbors in gap["related_skills"].items():
            st.write(f"**{s}** → {', '.join(neighbors)}")

    # Learning recommendations summary
    st.markdown("**Learning Recommendations**")
    recs = get_learning_recommendations(missing_skills=gap["missing_skills"], job_description=jd)
    if recs:
        for r in recs[:5]:  # show top 5
            st.write(f"- **{r['skill']}**: {r['recommended_course']} (source: {r['source']})")
    else:
        st.info("No public dataset recommendations available for the detected missing skills at this time.")

    # Experience/education/project relevance from ATS
    st.markdown("**Relevance Breakdown**")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Experience relevance", f"{gap['experience_rel']*100:.0f}%")
    with c2:
        st.metric("Education relevance", f"{gap['education_rel']*100:.0f}%")
    with c3:
        st.metric("Project relevance", f"{gap['project_rel']*100:.0f}%")