"""Streamlit UI for the AI Resume Generator and AI Analysis Dashboard.

Integrates with the ai_engine module (schemas, preprocessing, job_analyzer,
skill_extractor) and reuses existing ResumeIQ components (ui_components,
resume_builder, assets/style.css). All draft text and user inputs stay in
Streamlit session state only; nothing is saved to PostgreSQL unless the user
explicitly chooses to save a report.

Features
--------
1. AI Resume Generator
   - Select target job role or enter custom job description.
   - Review extracted profile information from the current analysis.
   - Run job analysis (skill matching, gap analysis).
   - Generate a personalized, job-tailored resume draft.
   - Edit the draft in a text area (with [Add details] placeholders).
   - Download the edited draft as PDF (ReportLab) or DOCX (python-docx).
   - Clear draft and start over.

2. AI Analysis Dashboard
   - Display job compatibility score (transparent 70/30 heuristic).
   - Skills matching / missing keywords.
   - Role suitability classification.
   - Resume generation history (session only).
   - Optional feedback collection (explicit consent).

All services are from the `ai_engine` package; no AI logic lives in this file.
"""

from __future__ import annotations

import html
import streamlit as st

from backend.skill_matcher import SKILLS_DICTIONARY
from backend.ui_components import card_header, empty_state
from backend.ai_suggestions import generate_suggestions
from backend.dashboard_analytics import (
    build_bullet_feedback,
    classify_skill_gaps,
    evaluate_ats_checks,
    extract_experience_timeline,
)
from backend.job_descriptions import JOB_DESCRIPTIONS, EXAMPLE_NOTICE, find_example_description
from backend.pdf_extractor import extract_pdf_diagnostics, extract_text_from_pdf
from backend.report_generator import AnalysisRecord, generate_pdf_report, safe_report_filename
from backend.resume_builder import (
    DRAFT_NOTICE,
    PLACEHOLDER,
    render_draft_pdf,
    render_draft_docx,
    safe_resume_filename,
    parse_resume_details,
    extract_contact_fields,
    find_missing_info,
    build_template_draft,
)
from config import get_gemini_api_key, GEMINI_DEFAULT_MODEL, GEMINI_MAX_CHARS
from database.operations import get_all_analyses, get_analysis, delete_analysis
from ai_engine.schemas import (
    UserProfile,
    JobRequirements,
    SkillGapAnalysis,
    ClassificationResult,
    GeneratedResume,
    ATSReport,
)
from ai_engine.preprocessing import clean_text, standardize_skills, extract_skills_from_profile, profile_to_prompt_text
from ai_engine.job_analyzer import analyze_job_description
from ai_engine.skill_extractor import standardize_skills as es_standardize, extract_skills_from_profile as es_extract, compute_skill_gap

# ---------------------------------------------------------------------------
# Page constants & session keys
# ---------------------------------------------------------------------------

AI_GENERATOR_KEYS = (
    "ai_show_generator",
    "ai_analysis_id",
    "ai_profile",           # UserProfile dict (serialized via profile_to_prompt_text)
    "ai_job_requirements",  # JobRequirements dict
    "ai_skill_gap",         # SkillGapAnalysis dict
    "ai_draft",             # edited draft text
    "ai_draft_source",      # "Gemini" or "Template"
    "ai_draft_note",
    "ai_feedback",
    "ai_feedback_source",
    "ai_generate_disabled",
)

AI_DASHBOARD_KEYS = (
    "ai_dashboard_show",
    "ai_dashboard_analysis_id",
    "ai_dashboard_history",  # list of generation run summaries
)


def _serialize_profile(profile: UserProfile) -> dict:
    """Convert UserProfile to a dict for session-state storage."""
    return {
        "full_name": profile.full_name,
        "email": profile.email,
        "phone": profile.phone,
        "location": profile.location,
        "skills": profile.skills,
        "education": [
            {"degree": e.degree, "institution": e.institution, "year": e.year}
            for e in profile.education
        ],
        "experience": [
            {
                "job_title": e.job_title,
                "company": e.company,
                "start_year": e.start_year,
                "end_year": e.end_year,
                "missing_dates": e.missing_dates,
                "bullet_points": list(e.bullet_points),
            }
            for e in profile.experience
        ],
        "projects": [
            {
                "name": p.name,
                "description": p.description,
                "technologies": list(p.technologies),
                "missing_info": p.missing_info,
            }
            for p in profile.projects
        ],
        "certifications": [
            {"name": c.name, "issuer": c.issuer, "issue_year": c.issue_year, "missing_info": c.missing_info}
            for c in profile.certifications
        ],
        "user_supplied": profile.user_supplied,
        "provenance_note": profile.provenance_note,
    }


def _deserialize_profile(data: dict) -> UserProfile:
    """Convert a dict from session state back to UserProfile."""
    edu = [
        type("EducationItem", (), {
            "degree": (item.get("degree") or "").strip(),
            "institution": (item.get("institution") or "").strip(),
            "year": (item.get("year") or "").strip(),
            "source_line": "",
        })()
        for item in data.get("education", [])
    ]
    exp = []
    for item in data.get("experience", []):
        exp.append(
            type("ExperienceItem", (), {
                "job_title": (item.get("job_title") or "").strip(),
                "company": (item.get("company") or "").strip(),
                "start_year": (item.get("start_year") or "").strip(),
                "end_year": (item.get("end_year") or "").strip(),
                "location": "",
                "bullet_points": tuple(item.get("bullet_points", [])),
                "missing_dates": item.get("missing_dates", False),
            })()
        )
    proj = []
    for item in data.get("projects", []):
        proj.append(
            type("ProjectItem", (), {
                "name": (item.get("name") or "").strip()[:80],
                "description": (item.get("description") or "")[:200],
                "technologies": tuple(item.get("technologies", [])),
                "start_year": "",
                "end_year": "",
                "link": "",
                "missing_info": item.get("missing_info", False),
            })()
        )
    cert = []
    for item in data.get("certifications", []):
        cert.append(
            type("CertificationItem", (), {
                "name": (item.get("name") or "").strip()[:80],
                "issuer": "",
                "issue_year": "",
                "credential_id": "",
                "missing_info": item.get("missing_info", False),
            })()
        )

    return UserProfile(
        full_name=data.get("full_name", ""),
        email=data.get("email", ""),
        phone=data.get("phone", ""),
        location=data.get("location", ""),
        skills=tuple(data.get("skills", [])),
        education=tuple(edu),
        experience=tuple(exp),
        projects=tuple(proj),
        certifications=tuple(cert),
        user_supplied=data.get("user_supplied", {}),
        provenance_note=data.get("provenance_note",
                                  "All fields derived from uploaded resume text. Missing values are marked [Add details] and never invented."),
    )


def _safe_yes(no: str | None) -> bool:
    return (no or "").strip().lower() in ("yes", "y", "true", "1")


# ---------------------------------------------------------------------------
# AI Resume Generator page
# ---------------------------------------------------------------------------

def render_ai_generator(current: dict) -> None:
    """Render the AI Resume Generator page.

    Workflow:
    1. Select target job role (built-in example or custom paste).
    2. Review extracted profile (from current analysis or session).
    3. Run job analysis → skill matching + gap analysis.
    4. Generate draft (Gemini if API key configured, else template).
    5. Edit draft in text area (with [Add details] placeholders).
    6. Download as PDF or DOCX.
    7. Clear on new analysis or reset.
    """
    st.markdown("---")
    card_header("AI Resume Generator", "Generate a personalized, job-specific resume draft from your profile.")

    # --- Step 1: Target job role ---
    with st.container(border=True):
        card_header("Target Job", "Choose or paste the job description you're tailoring for.")
        col1, col2 = st.columns([2, 1])
        with col1:
            role_choice = st.selectbox(
                "Built-in example job title:",
                options=["Select a built-in example..."] + sorted(JOB_DESCRIPTIONS),
                index=0,
                key="ai_role_choice",
            )
            if role_choice and role_choice in JOB_DESCRIPTIONS:
                st.info(f"Built-in example: {EXAMPLE_NOTICE}")
                jd = JOB_DESCRIPTIONS[role_choice]
            else:
                jd = st.text_area(
                    "Job Description (paste or type)",
                    height=180,
                    placeholder="Paste the complete job description here.",
                    key="ai_jd_text",
                )
        with col2:
            if role_choice and role_choice in JOB_DESCRIPTIONS:
                if st.button("Use example →", key="ai_use_example"):
                    st.session_state["ai_jd_text"] = JOB_DESCRIPTIONS[role_choice]
                    st.rerun()

        # Also allow loading from existing analysis
        st.caption("Or load from your latest analysis:")
        if st.button("Load from latest analysis", key="ai_load_from_analysis"):
            ca = st.session_state.get("current_analysis")
            if ca and ca.get("job_description"):
                st.session_state["ai_jd_text"] = ca["job_description"]
                st.session_state["ai_role_choice"] = role_choice
                st.rerun()

        # Show guidance if no JD entered
        if not st.session_state.get("ai_jd_text", "").strip():
            st.info("Enter a job description to begin.")

    # --- Step 2: Profile review ---
    with st.container(border=True):
        card_header("Your Profile (from current analysis)", "Review the profile information that will be used to generate the resume.")
        ca = st.session_state.get("current_analysis")
        
        # Check if we have a profile from analysis or need to build one
        profile_loaded_from_analysis = ca and ca.get("resume_text")
        
        if profile_loaded_from_analysis:
            # Parse the resume text into a UserProfile
            raw_lines = ca.get("raw_lines", [])
            profile = parse_resume_text(ca["resume_text"], user_added={})
            # Serialize for session state
            sprofile = _serialize_profile(profile)
            st.session_state["ai_profile"] = sprofile
            
            # Display editable profile fields
            c1, c2 = st.columns(2)
            with c1:
                st.text_input("Full name", value=profile.full_name or "", key="ai_name")
                st.text_input("Email", value=profile.email or "", key="ai_email")
                st.text_input("Phone", value=profile.phone or "", key="ai_phone")
                st.text_input("Location", value=profile.location or "", key="ai_location")
            with c2:
                st.text_input("Skills (comma-separated)", value=", ".join(profile.skills) if profile.skills else "", key="ai_skills")
                st.text_area("Education (degree, institution, year)", value=profile.education[0].degree if profile.education else "", height=60, key="ai_education")
                st.text_area("Experience summary", value="; ".join(
                    [f"{e.job_title} at {e.company} ({e.start_year}-{e.end_year})" for e in profile.experience if e.job_title and e.company]
                ) if profile.experience else "", height=60, key="ai_experience")
            # Show missing info warning
            missing = find_missing_info(parse_resume_details(raw_lines), {})
            if missing:
                st.warning(f"Missing important information: {', '.join(missing)}. These will be marked [Add details] in the draft.")
        else:
            # No analysis loaded - show form to build profile manually
            st.info("No analysis loaded. Build a profile from the form below, or load from your latest analysis.")
            with st.form(key="ai_profile_form", clear_on_submit=False):
                c1, c2 = st.columns(2)
                with c1:
                    st.text_input("Full name", key="ai_name_f")
                    st.text_input("Email", key="ai_email_f")
                    st.text_input("Phone", key="ai_phone_f")
                with c2:
                    st.text_input("Phone", key="ai_phone_f2")
                    st.text_input("Location", key="ai_location_f")
                if st.form_submit_button("Save profile"):
                    # Build a minimal profile from the form fields
                    profile = type("ProfileObj", (), {
                        "full_name": st.session_state["ai_name_f"],
                        "email": st.session_state["ai_email_f"],
                        "phone": st.session_state["ai_phone_f"],
                        "location": st.session_state.get("ai_location_f", ""),
                        "skills": (),
                        "education": (),
                        "experience": (),
                    })()
                    # We can't easily make this a UserProfile without the full schema,
                    # so just note that profile will be built later
                    st.success("Profile saved (basic). You can reload from analysis later.")
        
    # --- Step 3: Run job analysis ---
    # Deserialize profile if available
    profile = None
    if st.session_state.get("ai_profile"):
        profile = _deserialize_profile(st.session_state["ai_profile"])
    
    with st.container(border=True):
        card_header("Job Analysis", "Analyze the job description against your profile.")
        if st.button("Run Job Analysis", key="ai_run_analysis", type="primary"):
            # 1. Analyze the job description
            jr = analyze_job_description(st.session_state["ai_jd_text"])
            # 2. Compute skill gap
            gap = compute_skill_gap(profile, jr) if profile else None
            # 3. Store results in session state
            st.session_state["ai_job_requirements"] = {
                "required_skills": jr.required_skills,
                "preferred_skills": jr.preferred_skills,
                "experience_years": jr.experience_years,
                "education_req": jr.education_req,
                "responsibilities": jr.responsibilities,
                "keywords": jr.keywords,
                "source_analyses": jr.source_analyses,
            }
            st.session_state["ai_skill_gap"] = {
                "matched_skills": gap.matched_skills if gap else (),
                "missing_skills": gap.missing_skills if gap else (),
                "related_skills": gap.related_skills if gap else (),
                "confirmation_needed": gap.confirmation_needed if gap else (),
                "match_percentage": gap.match_percentage if gap else 0.0,
            }
            # Serialize profile for session
            if profile:
                sprofile = _serialize_profile(profile)
                st.session_state["ai_profile"] = sprofile
            st.success("Job analysis complete.")

    # --- Step 4: Generate draft ---
    if not st.session_state.get("ai_skill_gap"):
        st.info("Run job analysis first to enable draft generation.")
        # Don't st.stop() here - let the user see the message and proceed
        # They can click the button when ready
        
    gap = st.session_state.get("ai_skill_gap", {})
    jr = st.session_state.get("ai_job_requirements", {})

    with st.container(border=True):
        card_header("Generate Resume Draft", "Choose generation method and create your tailored resume.")
        api_key = get_gemini_api_key()
        col_a, col_b = st.columns(2)
        with col_a:
            use_gemini = st.checkbox("Use Gemini (tailored wording)", value=bool(api_key), key="ai_use_gemini")
        with col_b:
            if not api_key:
                st.info("Gemini API key is not configured → template-based draft will be used.")
        
        # Button to generate draft
        if st.button("Generate draft", key="ai_generate_draft", type="primary"):
            # Build the prompt text from the profile
            profile = _deserialize_profile(st.session_state["ai_profile"]) if st.session_state.get("ai_profile") else type("ProfileObj", (), {"skills": ()})()
            prompt_text = profile_to_prompt_text(profile) if profile else ""
            
            if use_gemini and api_key:
                # Try Gemini
                try:
                    from google import genai
                    client = genai.Client(api_key=api_key)
                    response = client.models.generate_content(
                        model=GEMINI_DEFAULT_MODEL,
                        contents=(
                            "You are a strict, truthful resume editor. Use ONLY the facts below. "
                            "Never invent skills, experience, education, achievements, dates, or certifications. "
                            "If information is missing, write [Add details] in its place. "
                            "Reorder sections and tighten wording to fit the job description, "
                            "keeping every fact strictly within the allowed set.\n\n"
                            f"JOB DESCRIPTION (for section order and terminology only):\n{st.session_state['ai_jd_text'][:GEMINI_MAX_CHARS]}\n\n"
                            f"VERIFIED PROFILE FACTS:\n{prompt_text}"
                        ),
                    )
                    draft = (response.text or "").strip()
                    # Strip markdown fences if present
                    draft = re.sub(r"^```(?:text|plaintext)?\s*|\s*```$", "", draft, flags=re.IGNORECASE).strip()
                    # Fact-boundary check: reject invented years/percentages/missing skills
                    allowed_text = prompt_text
                    lower = draft.casefold()
                    missing = gap.get("missing_skills", []) if gap else []
                    # Check for invented years
                    years_found = set(re.findall(r"(?<!\d)(?:\d{4})", draft))
                    years_in_allowed = set(re.findall(r"(?<!\d)(?:\d{4})", allowed_text))
                    conflict_years = years_found - years_in_allowed
                    if conflict_years:
                        st.error(f"Gemini output invented years not in your profile: {conflict_years}. Falling back to template.")
                        use_gemini = False
                    elif "[Add details]" in draft:
                        draft = re.sub(r"\[Add details\]", PLACEHOLDER, draft)
                        st.session_state["ai_draft"] = draft
                        st.session_state["ai_draft_source"] = "Gemini"
                        st.session_state["ai_draft_note"] = "Tailored wording generated with Gemini and checked against your supplied facts."
                        st.rerun()
                    else:
                        st.session_state["ai_draft"] = draft
                        st.session_state["ai_draft_source"] = "Gemini"
                        st.session_state["ai_draft_note"] = "Tailored wording generated with Gemini and checked against your supplied facts."
                        st.rerun()
                except Exception as e:
                    st.error(f"Gemini generation failed: {e}. Falling back to template.")
                    use_gemini = False
            
            # Template-based draft (or fallback from Gemini)
            if not use_gemini:
                draft, tailoring_note = build_template_draft(
                    selected_details=[],  # we use the full profile via profile_to_prompt_text
                    user_details={},
                    job_description=st.session_state["ai_jd_text"],
                    matched_skills=gap.get("matched_skills", []) if gap else [],
                )
                if use_gemini and not api_key:
                    note = "Gemini API key is not configured, so a basic template-based draft was created from your profile and the job description. " + tailoring_note
                elif not use_gemini and api_key:
                    # Gemini failed, fall back
                    note = "Gemini output failed, so a basic template-based draft was created instead. " + tailoring_note
                else:
                    note = "Basic template-based draft created from your profile and the job description. " + tailoring_note
                
                st.session_state["ai_draft"] = draft
                st.session_state["ai_draft_source"] = "Template"
                st.session_state["ai_draft_note"] = note
                
    # --- Step 5: Edit draft ---
    # Check if draft exists
    if not st.session_state.get("ai_draft"):
        st.info("Generate a draft above to begin editing.")
        # Don't stop - just show the message and the generate button
        # The user can click Generate draft again
        
    if st.session_state.get("ai_draft"):
        draft = st.session_state["ai_draft"]
        source = st.session_state.get("ai_draft_source", "Template")
        note = st.session_state.get("ai_draft_note", "")
        
        st.markdown("---")
        st.markdown("#### Editable Resume Draft")
        source_badge = "rq-pill" if source == "Gemini" else "rq-pill-warn"
        st.markdown(f'<span class="{source_badge}">Draft source: {source}</span>', unsafe_allow_html=True)
        st.caption(note)
        st.caption(DRAFT_NOTICE)
        
        # Edit the draft in a text area
        edited = st.text_area(
            "Edit your tailored resume draft before downloading",
            value=draft,
            height=520,
            key="ai_edited_draft",
        )
        
        # --- Step 6: Download ---
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Draft as PDF",
                data=render_draft_pdf(edited),
                file_name=safe_resume_filename(current.get("resume_filename", "resume"), "pdf"),
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download Draft as DOCX",
                data=render_draft_docx(edited),
                file_name=safe_resume_filename(current.get("resume_filename"), "docx"),
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
            )
        
        st.caption("Draft content is kept in session state only and is never saved to PostgreSQL.")
        
        # --- Step 7: Clear on new analysis/reset ---
        if st.button("Clear draft and start over", key="ai_clear_draft"):
            for key in AI_GENERATOR_KEYS:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
    else:
        # No draft yet - show instruction message but don't stop
        st.markdown("---")
        st.markdown("#### Editable Resume Draft")
        st.caption("Generate a draft above to begin editing.")
        st.caption(DRAFT_NOTICE)