"""ResumeIQ - AI Resume Analyzer (premium dark dashboard Streamlit interface).

Run with: streamlit run app.py
"""

from __future__ import annotations

import html
from io import BytesIO

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from backend.ai_suggestions import generate_suggestions
from backend.chat_assistant import RULE_BASED_NOTICE, chat_response
from backend.dashboard_analytics import (
    build_bullet_feedback,
    build_share_summary,
    calculate_signal_scores,
    classify_skill_gaps,
    evaluate_ats_checks,
    extract_experience_timeline,
)
from backend.job_descriptions import EXAMPLE_NOTICE, JOB_DESCRIPTIONS, find_example_description
from backend.pdf_extractor import (
    PDFExtractionError,
    extract_pdf_diagnostics,
    extract_text_from_pdf,
    validate_pdf_upload,
)
from backend.report_generator import AnalysisRecord, generate_pdf_report, safe_report_filename
from backend.resume_builder_ui import (
    clear_resume_builder,
    init_resume_builder,
    render_resume_builder,
)
from backend.ai_generator_ui import render_ai_generator
from backend.scoring_engine import analyze_resume
from backend.skill_matcher import SKILLS_DICTIONARY
from backend.ui_components import (
    card_header,
    empty_state,
    render_ats_card,
    render_experience_timeline_card,
    render_feedback_card,
    render_gauge_card,
    render_match_insights_card,
    render_sidebar,
    render_skill_gap_card,
    render_summary_actions,
    render_summary_middle,
    render_topbar,
)
from config import SKILL_COVERAGE_WEIGHT, STYLE_CSS_PATH, TEXT_SIMILARITY_WEIGHT, get_gemini_api_key
from database.connection import DatabaseConfigError, get_engine, init_db
from database.operations import delete_analysis, get_all_analyses, get_analysis, save_analysis

st.set_page_config(page_title="ResumeIQ - AI Resume Analyzer", page_icon="📄", layout="wide")

try:
    st.markdown(STYLE_CSS_PATH.read_text(encoding="utf-8"), unsafe_allow_html=True)
except OSError:
    pass


EXAMPLE_PLACEHOLDER = "Select a built-in example..."

SESSION_RESET_KEYS = (
    "current_analysis",
    "chat_messages",
    "chat_context",
    "confirm_delete_id",
    "loaded_example",
    "pending_title",
    "pending_description",
    "pending_clear_example",
    "job_title",
    "example_title",
    "job_description",
    "resume_uploader",
    "ai_show_generator",
    "ai_analysis_id",
    "ai_profile",
    "ai_job_requirements",
    "ai_skill_gap",
    "ai_draft",
    "ai_draft_source",
    "ai_draft_note",
    "ai_feedback",
    "ai_dashboard_show",
    "ai_dashboard_analysis_id",
    "ai_dashboard_history",
    "ai_skill_gap_show",
)


AI_GENERATOR_KEYS = (
    "ai_show_generator",
    "ai_analysis_id",
    "ai_profile",
    "ai_job_requirements",
    "ai_skill_gap",
    "ai_draft",
    "ai_draft_source",
    "ai_draft_note",
    "ai_feedback",
    "ai_feedback_source",
    "ai_generate_disabled",
)

AI_DASHBOARD_KEYS = (
    "ai_dashboard_show",
    "ai_dashboard_analysis_id",
    "ai_dashboard_history",
)


def clear_chat_context() -> None:
    """Clear the current in-memory analysis, chat, and draft context (session only)."""
    for key in ("current_analysis", "chat_messages", "chat_context"):
        st.session_state.pop(key, None)
    for key in AI_GENERATOR_KEYS:
        st.session_state.pop(key, None)
    for key in AI_DASHBOARD_KEYS:
        st.session_state.pop(key, None)
    clear_resume_builder()


def reset_app() -> None:
    """Clear all session-only inputs, chat messages, and resume context."""
    for key in SESSION_RESET_KEYS:
        st.session_state.pop(key, None)
    for key in AI_GENERATOR_KEYS:
        st.session_state.pop(key, None)
    for key in AI_DASHBOARD_KEYS:
        st.session_state.pop(key, None)
    clear_resume_builder()


def go_to_page(page: str) -> None:
    """Navigate using both session state and URL query parameters."""
    st.session_state["active_page"] = page
    st.query_params["page"] = page
    st.rerun()


def _on_example_select() -> None:
    """Queue a built-in example description for the next run."""
    choice = st.session_state["example_title"]
    if choice in JOB_DESCRIPTIONS:
        st.session_state["pending_title"] = choice
        st.session_state["pending_description"] = JOB_DESCRIPTIONS[choice]


def _on_title_change() -> None:
    """Auto-fill a matching built-in example, or flag an unknown custom title."""
    match = find_example_description(st.session_state["job_title"])
    if match:
        canonical, description = match
        st.session_state["pending_title"] = canonical
        st.session_state["pending_description"] = description
    else:
        st.session_state["pending_clear_example"] = True


def _apply_pending_lookup() -> None:
    """Apply queued lookup values before any widgets are instantiated."""
    description = st.session_state.pop("pending_description", None)
    if description is not None:
        title = st.session_state.pop("pending_title", description)
        st.session_state["job_title"] = title
        st.session_state["job_description"] = description
        st.session_state["loaded_example"] = (title, description)
        st.session_state.pop("pending_clear_example", None)
        return

    if st.session_state.pop("pending_clear_example", False):
        loaded = st.session_state.get("loaded_example")
        if loaded and st.session_state.get("job_description") == loaded[1]:
            st.session_state["job_description"] = ""
        st.session_state["loaded_example"] = None


def render_bullets(items: list[str], empty_message: str) -> None:
    """Render a simple, readable bullet list."""
    if items:
        body = "\n".join(f"- {html.escape(item)}" for item in items)
        st.markdown(body)
    else:
        st.markdown(f"<p class='rq-muted' style='font-style:italic;'>{html.escape(empty_message)}</p>",
                    unsafe_allow_html=True)


def render_chat() -> None:
    """Session-only follow-up chat grounded in the current analysis."""
    st.markdown("---")
    st.markdown("### Chat Assistant")
    st.caption(
        "Ask follow-up questions about your current score, matched skills, missing "
        "skills, or suggestions. Answers use only this analysis; chat messages and "
        "working resume context are kept in session state only (never in the database) "
        "and are cleared when you start a new analysis or reset the app. "
        + RULE_BASED_NOTICE
    )

    messages: list[dict] = st.session_state.get("chat_messages", [])
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a follow-up question about this analysis...", key="chat_input")
    if question and question.strip():
        context = st.session_state.get("chat_context")
        if not context:
            reply = "No active analysis. Analyze a resume first to ask follow-up questions."
            with st.chat_message("assistant"):
                st.markdown(reply)
            st.session_state["chat_messages"] = messages + [{"role": "assistant", "content": reply}]
            return

        messages.append({"role": "user", "content": question.strip()})
        with st.chat_message("user"):
            st.markdown(question.strip())

        answer, source = chat_response(
            question=question.strip(),
            history=messages[:-1],
            context=context,
        )
        if source == "Rule-based" and RULE_BASED_NOTICE not in answer:
            answer = f"{answer}\n\n{RULE_BASED_NOTICE}"
        with st.chat_message("assistant"):
            st.markdown(answer)
        messages.append({"role": "assistant", "content": answer})
        st.session_state["chat_messages"] = messages
        st.caption(f"Answer source: {source}")


def render_analysis_form() -> None:
    """PDF upload, job title lookup, editable job description, and Analyze action."""
    with st.container(border=True):
        card_header("Upload & Job Description", "PDF resume + target role requirements")
        uploaded = st.file_uploader(
            "Resume Upload (PDF only)",
            type=["pdf"],
            help="Upload a text-based PDF resume.",
            key="resume_uploader",
        )
        if uploaded is not None:
            st.caption(f"Uploaded file: {uploaded.name}")

        st.text_input(
            "Job Title",
            placeholder="e.g. Data Analyst or Python Developer",
            key="job_title",
            on_change=_on_title_change,
        )
        st.selectbox(
            "Load a built-in example job title",
            options=[EXAMPLE_PLACEHOLDER, *sorted(JOB_DESCRIPTIONS)],
            key="example_title",
            on_change=_on_example_select,
        )
        st.caption(f"Built-in example titles: {', '.join(sorted(JOB_DESCRIPTIONS))}.")

        title_value = st.session_state["job_title"].strip()
        example_match = find_example_description(title_value)
        loaded_example = st.session_state.get("loaded_example")

        if loaded_example and example_match and example_match[0] == loaded_example[0]:
            st.caption(f"Example description for {example_match[0]}: {EXAMPLE_NOTICE}")
        elif title_value and not example_match:
            st.info(
                f"'{title_value}' is not in the built-in example list. "
                "Please paste the complete job description below."
            )

        job_description = st.text_area(
            "Job Description",
            height=240,
            placeholder="Paste the complete job description here.",
            key="job_description",
        )

        if st.button("Analyze Resume", type="primary", key="analyze_btn"):
            clear_chat_context()
            try:
                if uploaded is None:
                    raise PDFExtractionError("Please upload a PDF resume before analyzing.")
                validate_pdf_upload(uploaded.name, uploaded.type)
                if not job_description.strip():
                    raise ValueError("Please paste the complete job description before analyzing.")

                with st.spinner("Extracting resume text and calculating your match..."):
                    pdf_bytes = uploaded.getvalue()
                    diagnostics = extract_pdf_diagnostics(BytesIO(pdf_bytes))
                    resume_text = extract_text_from_pdf(pdf_bytes)
                    result = analyze_resume(resume_text, job_description)
                    suggestions, source = generate_suggestions(
                        resume_text=result.resume_text,
                        job_description=result.job_description,
                        matched_skills=result.matched_skills,
                        missing_skills=result.missing_skills,
                    )
                    init_db()
                    analysis_id = save_analysis(
                        resume_filename=uploaded.name,
                        job_description=result.job_description,
                        extracted_resume_text=result.resume_text,
                        match_score=result.final_score,
                        skill_coverage=result.skill_coverage,
                        text_similarity=result.text_similarity,
                        matched_skills=result.matched_skills,
                        missing_skills=result.missing_skills,
                        suggestions=suggestions,
                    )
                    saved = get_analysis(analysis_id)
                    created_at = saved.created_at if saved else None

                current = {
                    "analysis_id": analysis_id,
                    "resume_filename": uploaded.name,
                    "resume_text": result.resume_text,
                    "raw_lines": diagnostics.get("raw_lines", []),
                    "diagnostics": diagnostics,
                    "job_description": result.job_description,
                    "matched_skills": result.matched_skills,
                    "missing_skills": result.missing_skills,
                    "skill_coverage": result.skill_coverage,
                    "text_similarity": result.text_similarity,
                    "final_score": result.final_score,
                    "explanation": result.explanation,
                    "suggestions": suggestions,
                    "suggestion_source": source,
                    "created_at": created_at,
                }
                st.session_state["current_analysis"] = current
                # Session-only chat context; no chat messages or working text are written to the DB.
                st.session_state["chat_context"] = dict(current)
                st.session_state["chat_messages"] = []
                st.success("Analysis complete and saved to PostgreSQL.")
            except (PDFExtractionError, ValueError, DatabaseConfigError, SQLAlchemyError) as exc:
                clear_chat_context()
                st.error(str(exc))
            except Exception as exc:
                clear_chat_context()
                st.error(f"Analysis failed ({type(exc).__name__}). Please try again.")


def render_results(current: dict) -> None:
    """Compact analysis results on the Analysis page."""
    st.markdown("---")
    card_header("Analysis Results", current["explanation"])

    score = current["final_score"]
    if score is None:
        st.warning(current["explanation"])
    else:
        st.markdown(
            f'<div class="rq-kpi" style="margin:0.2rem 0 0.7rem 0;">{int(round(score))}/100</div>',
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        coverage = current["skill_coverage"]
        st.metric("Skill coverage", "N/A" if coverage is None else f"{coverage:.1f}%")
    with col2:
        st.metric("Text similarity", f"{current['text_similarity']:.1f}%")

    st.markdown("#### Matched Skills")
    render_bullets(current["matched_skills"], "No matched skills detected.")
    st.markdown("#### Missing Skills")
    render_bullets(current["missing_skills"], "No missing skills detected.")
    st.markdown("#### AI Suggestions")
    source_note = (
        "Generated with Google Gemini."
        if current["suggestion_source"] == "Gemini"
        else "Rule-based suggestions (Gemini not configured or unavailable)."
    )
    st.caption(source_note)
    render_bullets(current["suggestions"], "No suggestions available.")

    record = AnalysisRecord(
        resume_filename=current["resume_filename"],
        job_description=current["job_description"],
        final_score=current["final_score"],
        skill_coverage=current["skill_coverage"],
        text_similarity=current["text_similarity"],
        matched_skills=current["matched_skills"],
        missing_skills=current["missing_skills"],
        suggestions=current["suggestions"],
        created_at=current["created_at"],
        diagnostics=current.get("diagnostics"),
    )
    st.download_button(
        label="Download PDF Report",
        data=generate_pdf_report(record),
        file_name=safe_report_filename(current["resume_filename"]),
        mime="application/pdf",
        type="primary",
    )
    with st.popover("Share Report"):
        st.caption("Copy this summary to share. No public link is created.")
        st.code(build_share_summary(current), language="text")
    if st.session_state.get("show_resume_builder"):
        render_resume_builder(current)
    elif st.button("Create tailored resume", key="tailor_btn_results"):
        init_resume_builder(current)
        st.rerun()
    if st.button("Open Full Dashboard →", key="open_dashboard_btn"):
        go_to_page("Dashboard")

    if st.button("AI Resume Generator →", key="ai_generator_btn_results"):
        st.session_state["active_page"] = "AI Generator"
        st.rerun()


def _row_to_current(item) -> dict:
    """Convert a saved SQLAlchemy Analysis row into the session analysis dict."""
    return {
        "analysis_id": item.id,
        "resume_filename": item.resume_filename,
        "resume_text": item.extracted_resume_text,
        "raw_lines": [line.strip() for line in item.extracted_resume_text.splitlines() if line.strip()],
        "diagnostics": None,
        "job_description": item.job_description,
        "matched_skills": [s.skill_name for s in item.matched_skills],
        "missing_skills": [s.skill_name for s in item.missing_skills],
        "skill_coverage": item.skill_coverage,
        "text_similarity": item.text_similarity,
        "final_score": item.match_score,
        "explanation": "Loaded from PostgreSQL. PDF-level formatting checks require re-uploading the PDF.",
        "suggestions": [s.suggestion_text for s in item.suggestions],
        "suggestion_source": "Saved",
        "created_at": item.created_at,
    }


def render_history() -> None:
    """Display saved analyses from PostgreSQL and allow deletion of any record."""
    try:
        analyses = get_all_analyses()
    except (DatabaseConfigError, SQLAlchemyError) as exc:
        st.error(
            f"Could not load analysis history: {type(exc).__name__}. "
            "Check that PostgreSQL is running and DATABASE_URL is set in .env."
        )
        return

    if not analyses:
        empty_state("No previous analyses found. Analyze a resume to save your first record.")
        return

    rows = [
        {
            "ID": item.id,
            "Resume file": item.resume_filename,
            "Match score": "N/A" if item.match_score is None else f"{int(round(item.match_score))}/100",
            "Skill coverage": "N/A" if item.skill_coverage is None else f"{item.skill_coverage:.1f}%",
            "Text similarity": "N/A" if item.text_similarity is None else f"{item.text_similarity:.1f}%",
            "Created at (UTC)": item.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for item in analyses
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    confirm_id = st.session_state.get("confirm_delete_id")
    for item in analyses:
        with st.expander(f"Details for #{item.id} - {item.resume_filename}", expanded=False):
            st.markdown("**Matched skills:** " + (", ".join(s.skill_name for s in item.matched_skills) or "None"))
            st.markdown("**Missing skills:** " + (", ".join(s.skill_name for s in item.missing_skills) or "None"))
            st.markdown("**Suggestions:**")
            render_bullets([s.suggestion_text for s in item.suggestions], "None saved.")
            if st.button("View in Dashboard", key=f"view_{item.id}"):
                current = _row_to_current(item)
                st.session_state["current_analysis"] = current
                st.session_state["chat_context"] = dict(current)
                st.session_state["chat_messages"] = []
                go_to_page("Dashboard")

            if confirm_id == item.id:
                st.warning(f"Delete analysis #{item.id} and its related records?")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Confirm delete", key=f"confirm_delete_{item.id}"):
                        try:
                            delete_analysis(item.id)
                            st.session_state.pop("confirm_delete_id", None)
                            clear_chat_context()
                            st.success(f"Deleted analysis #{item.id}.")
                            st.rerun()
                        except SQLAlchemyError:
                            st.error("Could not delete this analysis from PostgreSQL.")
                with c2:
                    if st.button("Cancel", key=f"cancel_delete_{item.id}"):
                        st.session_state.pop("confirm_delete_id", None)
                        st.rerun()
            else:
                if st.button("Delete this analysis", key=f"delete_{item.id}"):
                    st.session_state["confirm_delete_id"] = item.id
                    st.rerun()


def render_dashboard(current: dict | None) -> None:
    """Dashboard page: At-a-Glance, timeline, radar, heatmap, feedback, ATS checks."""
    render_topbar(
        "At-a-Glance",
        "Real-time resume-to-job-description analytics from your latest analysis.",
        eyebrow="DASHBOARD OVERVIEW",
    )

    if current is None:
        with st.container(border=True):
            card_header("No analysis loaded", "Meaningful empty state")
            empty_state(
                "Upload a PDF resume and a job description to populate the match gauge, "
                "experience timeline, skill gap heatmap, AI feedback loop, and ATS checks. "
                "No sample or fabricated results are shown."
            )
            if st.button("Start an Analysis →", type="primary", key="start_analysis_btn"):
                go_to_page("Analysis")
        return

    timeline = extract_experience_timeline(current.get("raw_lines"), current.get("resume_text", ""))
    signals = calculate_signal_scores(
        current.get("resume_text", ""), current["matched_skills"], current["missing_skills"]
    )
    gap_rows = classify_skill_gaps(
        current["matched_skills"], current["missing_skills"], current.get("resume_text", "")
    )
    feedback = build_bullet_feedback(
        raw_lines=current.get("raw_lines"),
        resume_text=current.get("resume_text", ""),
        job_description=current["job_description"],
        matched_skills=current["matched_skills"],
        missing_skills=current["missing_skills"],
        api_key=get_gemini_api_key(),
    )
    checks = evaluate_ats_checks(current.get("diagnostics"), current.get("skill_coverage"))

    col_gauge, col_summary, col_actions = st.columns([1.0, 1.35, 0.95])
    with col_gauge:
        render_gauge_card(current)
    with col_summary:
        render_summary_middle(current, timeline)
    with col_actions:
        render_summary_actions(current)
        if not st.session_state.get("show_resume_builder") and st.button(
            "Create tailored resume", key="tailor_btn_dashboard"
        ):
            init_resume_builder(current)
            st.rerun()

    render_experience_timeline_card(current, timeline, signals)
    render_skill_gap_card(current, gap_rows)
    render_feedback_card(current, feedback)
    render_ats_card(checks, current)
    render_match_insights_card(checks, current)
    if st.session_state.get("show_resume_builder"):
        render_resume_builder(current)
    render_chat()


def render_analysis_page(_current: dict | None = None) -> None:
    """Analysis page: input form plus compact results and chat."""
    render_topbar(
        "Analysis",
        "Upload a text-based PDF resume, choose or paste a job description, and calculate your match.",
        eyebrow="NEW ANALYSIS",
    )
    render_analysis_form()
    # The form may have produced a new analysis during this script run.
    current = st.session_state.get("current_analysis")
    if current is not None:
        render_results(current)
        render_chat()


def render_job_postings_page() -> None:
    """Job Postings page: built-in example descriptions clearly labeled as examples."""
    render_topbar(
        "Job Postings",
        "Built-in example job descriptions; real requirements vary by employer.",
        eyebrow="EXAMPLE LIBRARY",
    )
    for title, description in JOB_DESCRIPTIONS.items():
        with st.container(border=True):
            card_header(title, EXAMPLE_NOTICE)
            with st.expander("Preview example description", expanded=False):
                st.text(description)
            if st.button(f"Use '{title}' example →", key=f"use_example_{title}"):
                st.session_state["job_title"] = title
                st.session_state["job_description"] = description
                st.session_state["loaded_example"] = (title, description)
                st.session_state["example_title"] = EXAMPLE_PLACEHOLDER
                st.session_state.pop("pending_clear_example", None)
                go_to_page("Analysis")


def render_reports_page() -> None:
    """Reports page: download real PDF reports from saved PostgreSQL records."""
    render_topbar(
        "Reports",
        "Download annotated PDF reports for analyses saved in PostgreSQL.",
        eyebrow="SAVED REPORTS",
    )
    try:
        analyses = get_all_analyses()
    except (DatabaseConfigError, SQLAlchemyError):
        st.error("PostgreSQL is unavailable. Check DATABASE_URL in .env.")
        return
    if not analyses:
        empty_state("No saved reports yet. Complete an analysis to generate your first PDF report.")
        return
    for item in analyses:
        with st.container(border=True):
            score = "N/A" if item.match_score is None else f"{int(round(item.match_score))}/100"
            card_header(f"#{item.id} · {item.resume_filename}", f"Score {score} · {item.created_at}")
            record = AnalysisRecord(
                resume_filename=item.resume_filename,
                job_description=item.job_description,
                final_score=item.match_score,
                skill_coverage=item.skill_coverage,
                text_similarity=item.text_similarity or 0.0,
                matched_skills=[s.skill_name for s in item.matched_skills],
                missing_skills=[s.skill_name for s in item.missing_skills],
                suggestions=[s.suggestion_text for s in item.suggestions],
                created_at=item.created_at,
            )
            st.download_button(
                "Download Annotated PDF",
                data=generate_pdf_report(record),
                file_name=safe_report_filename(item.resume_filename),
                mime="application/pdf",
                key=f"report_download_{item.id}",
            )


def render_settings_page() -> None:
    """Settings page: real configuration status and session controls."""
    render_topbar(
        "Settings",
        "Connection status, scoring configuration, and session controls.",
        eyebrow="WORKSPACE SETTINGS",
    )
    with st.container(border=True):
        card_header("Configuration Status", "Read-only status of your current environment")
        try:
            tables = inspect_tables()
            st.markdown(f"**PostgreSQL:** connected · tables: {', '.join(tables)}")
        except Exception as exc:
            st.markdown(f"**PostgreSQL:** unavailable ({type(exc).__name__})")
        st.markdown(
            "**Gemini API:** "
            + ("configured for conversational chat and suggestions"
               if get_gemini_api_key() else "not configured (rule-based fallback active)")
        )
        st.markdown(f"**Skills dictionary:** {len(SKILLS_DICTIONARY)} canonical skills with aliases")
        st.markdown(
            f"**Scoring:** ({int(SKILL_COVERAGE_WEIGHT * 100)}% × Skill Coverage) + "
            f"({int(TEXT_SIMILARITY_WEIGHT * 100)}% × TF-IDF Similarity)"
        )
        st.caption("No API keys or passwords are displayed here. Configure them in .env or Streamlit Secrets.")
    with st.container(border=True):
        card_header("Session Controls", "Chat and resume context are kept in memory only")
        if st.button("Reset App / Clear Chat", key="reset_btn_settings"):
            reset_app()
            st.rerun()


def inspect_tables() -> list[str]:
    """Return table names from the configured PostgreSQL database."""
    from sqlalchemy import inspect

    return sorted(inspect(get_engine()).get_table_names())


def main() -> None:
    _apply_pending_lookup()
    try:
        analyses_count = len(get_all_analyses())
    except (DatabaseConfigError, SQLAlchemyError):
        analyses_count = 0

    active = render_sidebar(analyses_count)

    if st.session_state.get("confirm_delete_id") is None and st.button(
        "Reset App / Clear Chat", key="reset_btn"
    ):
        reset_app()
        st.rerun()

    # Re-read after widgets/actions may have updated the current analysis in this run.
    current = st.session_state.get("current_analysis")

    if active == "Dashboard":
        render_dashboard(current)
    elif active == "Analysis":
        render_analysis_page(current)
    elif active == "My Resumes":
        render_topbar("My Resumes", "Browse, inspect, and delete saved PostgreSQL analyses.", eyebrow="SAVED ANALYSES")
        render_history()
    elif active == "Job Postings":
        render_job_postings_page()
    elif active == "Reports":
        render_reports_page()
    elif active == "Settings":
        render_settings_page()
    elif active == "Skill Gap":
        render_skill_gap_page(current)
    elif active == "AI Generator":
        render_ai_generator(current)
if __name__ == "__main__":
    main()
