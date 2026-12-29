"""ResumeIQ - AI Resume Analyzer (single-page Streamlit interface).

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
from backend.job_descriptions import EXAMPLE_NOTICE, JOB_DESCRIPTIONS, find_example_description
from backend.pdf_extractor import PDFExtractionError, extract_text_from_pdf, validate_pdf_upload
from backend.report_generator import AnalysisRecord, generate_pdf_report, safe_report_filename
from backend.scoring_engine import analyze_resume
from config import STYLE_CSS_PATH
from database.connection import DatabaseConfigError, init_db
from database.operations import delete_analysis, get_all_analyses, save_analysis

st.set_page_config(page_title="ResumeIQ - AI Resume Analyzer", page_icon="📄", layout="centered")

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
)


def clear_chat_context() -> None:
    """Clear the current in-memory analysis and chat context (session state only)."""
    for key in ("current_analysis", "chat_messages", "chat_context"):
        st.session_state.pop(key, None)


def reset_app() -> None:
    """Clear all session-only inputs, chat messages, and resume context."""
    for key in SESSION_RESET_KEYS:
        st.session_state.pop(key, None)


def render_chat() -> None:
    """Session-only follow-up chat grounded in the current analysis."""
    st.markdown("---")
    st.markdown("## Chat Assistant")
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

    question = st.chat_input(
        "Ask a follow-up question about this analysis...",
        key="chat_input",
    )
    if question and question.strip():
        context = st.session_state.get("chat_context")
        if not context:
            st.session_state["chat_messages"] = messages
            with st.chat_message("assistant"):
                st.markdown("No active analysis. Analyze a resume first to ask follow-up questions.")
            st.session_state["chat_messages"].append(
                {"role": "assistant", "content": "No active analysis. Analyze a resume first to ask follow-up questions."}
            )
            return

        messages.append({"role": "user", "content": question.strip()})
        with st.chat_message("user"):
            st.markdown(question.strip())

        answer, source = chat_response(
            question=question.strip(),
            history=messages[:-1],
            context=context,
        )
        if source == "Rule-based":
            answer = answer if RULE_BASED_NOTICE in answer else f"{answer}\n\n{RULE_BASED_NOTICE}"
        with st.chat_message("assistant"):
            st.markdown(answer)
        messages.append({"role": "assistant", "content": answer})
        st.session_state["chat_messages"] = messages
        st.caption(f"Answer source: {source}")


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
        st.markdown(f"<p class='rq-empty'>{html.escape(empty_message)}</p>", unsafe_allow_html=True)


def render_results(current: dict) -> None:
    """Display score, skills, suggestions, and the PDF report download button."""
    st.markdown("## Analysis Results")

    score = current["final_score"]
    if score is None:
        st.warning(current["explanation"])
    else:
        st.markdown(
            f"""
            <div class="rq-score-card">
              <div class="rq-score">{int(round(score))}/100</div>
              <div class="rq-score-caption">Final match score (70% skill coverage + 30% TF-IDF similarity)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        coverage = current["skill_coverage"]
        st.metric("Skill coverage", "N/A" if coverage is None else f"{coverage:.1f}%")
    with col2:
        st.metric("Text similarity", f"{current['text_similarity']:.1f}%")
    st.caption(current["explanation"])

    st.markdown("### A. Matched Skills")
    render_bullets(current["matched_skills"], "No matched skills detected.")

    st.markdown("### B. Missing Skills")
    render_bullets(current["missing_skills"], "No missing skills detected.")

    st.markdown("### C. AI Suggestions")
    source_note = (
        "Generated with Google Gemini."
        if current["suggestion_source"] == "Gemini"
        else "Rule-based suggestions (Gemini not configured or unavailable)."
    )
    st.caption(source_note)
    render_bullets(current["suggestions"], "No suggestions available.")

    st.markdown("### D. Download Report")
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
    )
    pdf_bytes = generate_pdf_report(record)
    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name=safe_report_filename(current["resume_filename"]),
        mime="application/pdf",
        type="primary",
    )


def render_history() -> None:
    """Display saved analyses from PostgreSQL and allow deletion of any record."""
    st.markdown("---")
    st.markdown("## Analysis History")

    try:
        analyses = get_all_analyses()
    except (DatabaseConfigError, SQLAlchemyError) as exc:
        st.error(
            f"Could not load analysis history: {type(exc).__name__}. "
            "Check that PostgreSQL is running and DATABASE_URL is set in .env."
        )
        return

    if not analyses:
        st.info("No previous analyses found. Analyze a resume to save your first record.")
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


def main() -> None:
    _apply_pending_lookup()
    st.markdown(
        """
        <h1>ResumeIQ</h1>
        <div class="rq-subtitle">AI Resume Analyzer</div>
        <div class="rq-description">
          A web app that scores how well a resume matches a specific job description
          and shows exactly what is missing.
        </div>
        <div class="rq-note">
          Transparent heuristic: 70% skill coverage + 30% TF-IDF text similarity.
          This is not a commercial ATS score or a prediction of hiring success.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Reset App / Clear Chat", key="reset_btn"):
        reset_app()
        st.rerun()

    st.markdown("## Upload & Analyze")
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
                resume_text = extract_text_from_pdf(BytesIO(uploaded.getvalue()))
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
                from database.operations import get_analysis

                saved = get_analysis(analysis_id)
                created_at = saved.created_at if saved else None

            current = {
                "analysis_id": analysis_id,
                "resume_filename": uploaded.name,
                "resume_text": result.resume_text,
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
        except (PDFExtractionError, ValueError, DatabaseConfigError, SQLAlchemyError) as exc:
            clear_chat_context()
            st.error(str(exc))
        except Exception as exc:
            clear_chat_context()
            st.error(f"Analysis failed ({type(exc).__name__}). Please try again.")

    if "current_analysis" in st.session_state:
        st.markdown("---")
        render_results(st.session_state["current_analysis"])
        render_chat()

    render_history()


if __name__ == "__main__":
    main()
