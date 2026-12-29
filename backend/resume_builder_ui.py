"""Streamlit UI for the optional, session-only tailored resume builder."""

from __future__ import annotations

import streamlit as st

from backend.resume_builder import (
    DRAFT_NOTICE,
    PLACEHOLDER,
    ResumeDetail,
    extract_contact_fields,
    find_missing_info,
    generate_resume_draft,
    parse_resume_details,
    render_draft_docx,
    render_draft_pdf,
    safe_resume_filename,
)
from backend.ui_components import card_header, empty_state
from config import get_gemini_api_key

USER_DETAIL_KEYS = (
    "rb_user_name",
    "rb_user_email",
    "rb_user_phone",
    "rb_user_location",
    "rb_user_links",
    "rb_user_education",
    "rb_user_certifications",
    "rb_user_notes",
)

RESUME_BUILDER_STATE_KEYS = (
    "show_resume_builder",
    "rb_analysis_id",
    "rb_details",
    "rb_draft",
    "rb_draft_source",
    "rb_draft_note",
    *USER_DETAIL_KEYS,
)


def clear_resume_builder() -> None:
    """Remove all session-only resume builder state."""
    for key in list(st.session_state.keys()):
        if key.startswith("rb_sel_") or key in RESUME_BUILDER_STATE_KEYS:
            st.session_state.pop(key, None)


def init_resume_builder(current: dict) -> None:
    """Initialize the builder from the current analysis (session state only)."""
    clear_resume_builder()
    details = parse_resume_details(current.get("raw_lines"), current.get("resume_text", ""))
    contact = extract_contact_fields(details)

    st.session_state["show_resume_builder"] = True
    st.session_state["rb_analysis_id"] = current.get("analysis_id")
    st.session_state["rb_details"] = details
    for detail in details:
        st.session_state[f"rb_sel_{detail.id}"] = True

    st.session_state["rb_user_name"] = contact["name"]
    st.session_state["rb_user_email"] = contact["email"]
    st.session_state["rb_user_phone"] = contact["phone"]
    st.session_state["rb_user_links"] = contact["links"]
    st.session_state["rb_user_location"] = ""
    st.session_state["rb_user_education"] = ""
    st.session_state["rb_user_certifications"] = ""
    st.session_state["rb_user_notes"] = ""
    st.session_state["rb_draft"] = ""
    st.session_state["rb_draft_source"] = ""
    st.session_state["rb_draft_note"] = ""


USER_DETAIL_FIELD_MAP = {
    "rb_user_name": "name",
    "rb_user_email": "email",
    "rb_user_phone": "phone",
    "rb_user_location": "location",
    "rb_user_links": "links",
    "rb_user_education": "education",
    "rb_user_certifications": "certifications",
    "rb_user_notes": "notes",
}


def _user_details() -> dict[str, str]:
    return {
        field: str(st.session_state.get(key, "") or "").strip()
        for key, field in USER_DETAIL_FIELD_MAP.items()
    }


def _selected_details(details: list[ResumeDetail]) -> list[ResumeDetail]:
    return [d for d in details if st.session_state.get(f"rb_sel_{d.id}", False)]


def render_resume_builder(current: dict) -> None:
    """Render the editable tailored-resume draft generator and PDF/DOCX downloads."""
    if st.session_state.get("rb_analysis_id") != current.get("analysis_id"):
        init_resume_builder(current)

    details: list[ResumeDetail] = st.session_state.get("rb_details", [])
    user_details = _user_details()
    selected = _selected_details(details)

    st.markdown("---")
    with st.container(border=True):
        card_header(
            "Create Tailored Resume",
            "Optional editable draft built only from your resume and the details you provide.",
        )
        st.warning(DRAFT_NOTICE)

        api_key = get_gemini_api_key()
        if api_key:
            mode = st.radio(
                "Draft generation method",
                options=["Gemini (tailored wording)", "Basic template (verbatim sections)"],
                horizontal=True,
                key="rb_mode",
            )
            prefer_gemini = mode.startswith("Gemini")
        else:
            st.info(
                "Gemini API key is not configured. AI generation requires GEMINI_API_KEY "
                "in .env (or Streamlit Secrets). You can still generate a basic "
                "template-based draft from your selected resume details below."
            )
            prefer_gemini = False

        with st.expander("Add or correct your details (optional, session only)", expanded=False):
            st.caption(
                "Leave a field blank to use what was detected in the resume or to mark "
                "it as [Add details]. Nothing entered here is saved to the database."
            )
            st.text_input("Full name", key="rb_user_name")
            c1, c2 = st.columns(2)
            with c1:
                st.text_input("Email", key="rb_user_email")
            with c2:
                st.text_input("Phone", key="rb_user_phone")
            c3, c4 = st.columns(2)
            with c3:
                st.text_input("Location", key="rb_user_location")
            with c4:
                st.text_input("Links (LinkedIn / GitHub / portfolio)", key="rb_user_links")
            st.text_input("Education (add if missing from your resume)", key="rb_user_education")
            st.text_input("Certifications (add if missing from your resume)", key="rb_user_certifications")
            st.text_area("Other details to include", height=80, key="rb_user_notes")

        missing = find_missing_info(selected or details, user_details)
        if missing:
            st.warning(
                "Important information missing: " + ", ".join(missing) + ". "
                f"Provide it above or the draft will mark it as {PLACEHOLDER}."
            )
        else:
            st.caption("Key identifying details were found; review them carefully before downloading.")

        st.markdown("#### Choose existing resume details to include")
        if not details:
            empty_state("No selectable lines were extracted from this resume. Add your details above to create a draft.")
        else:
            c_all, c_none = st.columns(2)
            with c_all:
                if st.button("Select all details", key="rb_select_all"):
                    for detail in details:
                        st.session_state[f"rb_sel_{detail.id}"] = True
                    st.rerun()
            with c_none:
                if st.button("Deselect all", key="rb_select_none"):
                    for detail in details:
                        st.session_state[f"rb_sel_{detail.id}"] = False
                    st.rerun()

            sections: dict[str, list[ResumeDetail]] = {}
            for detail in details:
                sections.setdefault(detail.section, []).append(detail)
            labels = {
                "header": "Header / Contact",
                "summary": "Summary",
                "skills": "Skills",
                "experience": "Experience",
                "projects": "Projects",
                "education": "Education",
                "certifications": "Certifications",
                "languages": "Languages",
                "awards": "Awards",
                "additional": "Additional",
            }
            for section, items in sections.items():
                st.markdown(f"**{labels.get(section, section.title())}**")
                for detail in items:
                    st.checkbox(detail.text[:160], key=f"rb_sel_{detail.id}")

        if st.button("Generate tailored draft", type="primary", key="rb_generate_btn"):
            if not selected and not any(user_details.values()):
                st.error("Select at least one resume detail or provide your details first.")
            else:
                draft, source, note = generate_resume_draft(
                    selected_details=selected,
                    user_details=user_details,
                    job_description=current["job_description"],
                    matched_skills=current["matched_skills"],
                    missing_skills=current["missing_skills"],
                    prefer_gemini=prefer_gemini,
                )
                st.session_state["rb_draft"] = draft
                st.session_state["rb_draft_source"] = source
                st.session_state["rb_draft_note"] = note

        if st.session_state.get("rb_draft"):
            st.markdown("---")
            st.markdown("#### Editable Resume Draft")
            source = st.session_state.get("rb_draft_source", "Template")
            badge = "rq-pill" if source == "Gemini" else "rq-pill-warn"
            st.markdown(
                f'<span class="{badge}">Draft source: {source}</span>',
                unsafe_allow_html=True,
            )
            st.caption(st.session_state.get("rb_draft_note", ""))
            st.caption(DRAFT_NOTICE)
            st.text_area(
                "Edit your tailored resume draft before downloading",
                height=520,
                key="rb_draft",
            )
            draft_text = st.session_state["rb_draft"]
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Draft as PDF",
                    data=render_draft_pdf(draft_text),
                    file_name=safe_resume_filename(current["resume_filename"], "pdf"),
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
            with d2:
                st.download_button(
                    "Download Draft as DOCX",
                    data=render_draft_docx(draft_text),
                    file_name=safe_resume_filename(current["resume_filename"], "docx"),
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )
            st.caption("Draft content is kept in session state only and is never saved to PostgreSQL.")

        if st.button("Close Resume Builder", key="rb_close_btn"):
            clear_resume_builder()
            st.rerun()
