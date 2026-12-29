"""Reusable Streamlit dashboard components for the dark SaaS ResumeIQ UI."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from backend.dashboard_analytics import HEATMAP_CATEGORIES, build_share_summary
from backend.report_generator import AnalysisRecord, generate_pdf_report, safe_report_filename

NAV_ITEMS = (
    ("Dashboard", "dashboard"),
    ("Analysis", "analysis"),
    ("My Resumes", "resumes"),
    ("Job Postings", "postings"),
    ("Reports", "reports"),
    ("Settings", "settings"),
    ("AI Generator", "ai_generator"),
    ("AI Dashboard", "ai_dashboard"),
    ("Skill Gap", "skill_gap"),
)

# Lucide-style 24x24 outline icons.
_ICON_PATHS = {
    "dashboard": '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
    "analysis": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><circle cx="11" cy="14" r="2.5"/><path d="m13 16 2.5 2.5"/>',
    "resumes": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h6"/>',
    "postings": '<rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 7V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v2"/><path d="M2 13h20"/>',
    "reports": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 17v-4M12 17v-7M16 17v-2"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.6 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.6a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9c.14.33.42.6.77.76l.08.04a2 2 0 1 1-1.79 3.56l-.08-.04a1.65 1.65 0 0 0-.98-1.32z"/>',
}

CHART_COLORS = {
    "accent": "#00C99A",
    "accent2": "#12B886",
    "warning": "#F4B942",
    "orange": "#F59E0B",
    "danger": "#E34B72",
    "text": "#F1F5F9",
    "muted": "#9AAABD",
    "border": "#2B4055",
    "card": "#192A3D",
}


def icon(name: str, size: int = 17) -> str:
    """Return a Lucide-style inline SVG icon."""
    path = _ICON_PATHS.get(name, "")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;">{path}</svg>'
    )


def _chart_layout(height: int = 280, **kwargs) -> dict:
    base = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": CHART_COLORS["text"], "size": 11},
        "margin": {"l": 10, "r": 10, "t": 16, "b": 10},
        "height": height,
    }
    base.update(kwargs)
    return base


def render_sidebar(analyses_count: int) -> str:
    """Render the dark navigation sidebar and return the active page name."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="rq-brand">
              <div class="rq-logo">RQ</div>
              <div>
                <div class="rq-brand-name">ResumeIQ</div>
                <div class="rq-brand-sub">AI Resume Analyzer</div>
              </div>
            </div>
            <div class="rq-profile">
              <div class="rq-avatar">U</div>
              <div>
                <div class="rq-profile-name">Local Workspace</div>
                <div class="rq-profile-status"><span class="rq-status-dot"></span>Analysis engine ready</div>
              </div>
            </div>
            <div class="rq-nav-group-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )

        query_page = st.query_params.get("page", "")
        if query_page in {item[0] for item in NAV_ITEMS}:
            st.session_state["active_page"] = query_page
        active = st.session_state.get("active_page", "Dashboard")
        if active not in {item[0] for item in NAV_ITEMS}:
            active = "Dashboard"

        links = []
        for label, icon_name in NAV_ITEMS:
            css = "rq-nav-item rq-nav-active" if label == active else "rq-nav-item"
            links.append(
                f'<a class="{css}" href="/?page={label}" target="_self">'
                f'<span class="rq-nav-icon">{icon(icon_name)}</span>{label}</a>'
            )
        st.markdown("".join(links), unsafe_allow_html=True)

        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
        light_mode = st.toggle("Light appearance", key="light_mode")
        if light_mode:
            st.markdown(
                """
                <style>
                :root {
                  --rq-bg: #F1F5F9; --rq-sidebar: #E2E8F0; --rq-dashboard: #F8FAFC;
                  --rq-card: #FFFFFF; --rq-card-2: #F1F5F9; --rq-input: #FFFFFF;
                  --rq-text: #0F172A; --rq-muted: #475569; --rq-border: #CBD5E1;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            f"""
            <div class="rq-sidebar-footer">
              <div>Saved analyses: <b style="color:var(--rq-accent)">{analyses_count}</b></div>
              <div style="margin-top:0.25rem;">ResumeIQ v2.0 · Portfolio</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return active


def render_topbar(title: str, subtitle: str, eyebrow: str = "RESUMEIQ WORKSPACE") -> None:
    """Render the dashboard page heading."""
    st.markdown(
        f"""
        <div class="rq-topbar">
          <div>
            <div class="rq-eyebrow">{html.escape(eyebrow)}</div>
            <div class="rq-page-title">{html.escape(title)}</div>
            <div class="rq-page-sub">{html.escape(subtitle)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card_header(title: str, subtitle: str = "") -> None:
    """Render a consistent card title/subtitle inside a bordered container."""
    st.markdown(f'<div class="rq-card-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="rq-card-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def empty_state(message: str) -> None:
    """Render an informative empty state."""
    st.markdown(f'<div class="rq-empty">{html.escape(message)}</div>', unsafe_allow_html=True)


def plotly_gauge(score: float) -> go.Figure:
    """Build a real match-score gauge from the analysis result."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(float(score), 1),
        number={"suffix": "%", "font": {"size": 38, "color": CHART_COLORS["accent"]}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": CHART_COLORS["muted"],
                     "tickfont": {"size": 9, "color": CHART_COLORS["muted"]}},
            "bar": {"color": CHART_COLORS["accent"], "thickness": 0.28},
            "bgcolor": CHART_COLORS["card"],
            "bordercolor": CHART_COLORS["border"],
            "borderwidth": 1,
            "steps": [
                {"range": [0, 40], "color": "rgba(227, 75, 114, 0.16)"},
                {"range": [40, 70], "color": "rgba(244, 185, 66, 0.16)"},
                {"range": [70, 100], "color": "rgba(0, 201, 154, 0.16)"},
            ],
            "threshold": {"line": {"color": CHART_COLORS["text"], "width": 2}, "thickness": 0.7, "value": score},
        },
    ))
    fig.update_layout(_chart_layout(height=225, margin={"l": 24, "r": 24, "t": 30, "b": 10}))
    return fig


def plotly_timeline(entries: list[dict]) -> go.Figure:
    """Build a horizontal employment timeline from parsed resume year ranges."""
    labels = [f"{e['start']} – {'Present' if e['is_current'] else e['end']}  ·  {e['label'][:46]}" for e in entries]
    fig = go.Figure(go.Bar(
        x=[e["duration"] for e in entries],
        y=labels,
        orientation="h",
        marker={"color": [CHART_COLORS["accent"], CHART_COLORS["accent2"]] * len(entries),
                "line": {"color": CHART_COLORS["border"], "width": 0.5}},
        text=[f"{e['duration']} yr" for e in entries],
        textposition="outside",
        textfont={"color": CHART_COLORS["text"], "size": 10},
        customdata=[[e["start"], e["end"], e["duration"]] for e in entries],
        hovertemplate="%{y}<br>Start: %{customdata[0]}<br>End: %{customdata[1]}<br>Duration: %{customdata[2]} yr<extra></extra>",
    ))
    fig.update_layout(_chart_layout(
        height=max(180, 62 * len(entries) + 70),
        xaxis={"title": {"text": "Years", "font": {"color": CHART_COLORS["muted"]}},
               "gridcolor": CHART_COLORS["border"], "zerolinecolor": CHART_COLORS["border"]},
        yaxis={"autorange": "reversed", "tickfont": {"color": CHART_COLORS["text"], "size": 10}},
        margin={"l": 10, "r": 48, "t": 16, "b": 36},
    ))
    return fig


def plotly_radar(signals: dict) -> go.Figure | None:
    """Build a 3-dimension radar chart using only dimensions with real evidence."""
    available = [(name, info["value"]) for name, info in signals.items() if info.get("value") is not None]
    if len(available) < 2:
        return None
    theta = [name for name, _ in available]
    values = [float(value) for _, value in available]
    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=theta + [theta[0]],
        fill="toself",
        line={"color": CHART_COLORS["accent"], "width": 2},
        fillcolor="rgba(0, 201, 154, 0.22)",
        marker={"color": CHART_COLORS["accent"], "size": 6},
    ))
    fig.update_layout(_chart_layout(
        height=270,
        polar={
            "bgcolor": "rgba(0,0,0,0)",
            "radialaxis": {"range": [0, 100], "gridcolor": CHART_COLORS["border"],
                           "tickfont": {"color": CHART_COLORS["muted"], "size": 9}, "angle": 90},
            "angularaxis": {"gridcolor": CHART_COLORS["border"],
                            "tickfont": {"color": CHART_COLORS["text"], "size": 11}},
        },
        showlegend=False,
        margin={"l": 36, "r": 36, "t": 24, "b": 24},
    ))
    return fig


def plotly_heatmap(gap_rows: list[dict]) -> go.Figure | None:
    """Build a discrete skill-gap heatmap with required skills as columns."""
    if not gap_rows:
        return None
    palette = {
        "Matched": (0, CHART_COLORS["accent"]),
        "Partial Match": (1, CHART_COLORS["warning"]),
        "Keyword Gap": (2, CHART_COLORS["orange"]),
        "Missing": (3, CHART_COLORS["danger"]),
    }
    skills = [row["skill"] for row in gap_rows]
    codes = [[palette[row["category"]][0] for row in gap_rows]]
    labels = [[row["category"] for row in gap_rows]]
    notes = [[row["note"] for row in gap_rows]]
    colorscale = [
        [0.0, CHART_COLORS["accent"]],
        [0.333, CHART_COLORS["warning"]],
        [0.667, CHART_COLORS["orange"]],
        [1.0, CHART_COLORS["danger"]],
    ]
    fig = go.Figure(go.Heatmap(
        z=codes, x=skills, y=["Requirement status"],
        colorscale=colorscale, zmin=0, zmax=3, showscale=False,
        text=labels, texttemplate="%{text}",
        textfont={"color": "#071624", "size": 10, "family": "Inter, Segoe UI, sans-serif"},
        hovertext=notes, hoverinfo="text+x",
        xgap=4, ygap=4,
    ))
    fig.update_layout(_chart_layout(
        height=max(145, 52 + 18 * min(len(skills), 24)),
        xaxis={"tickangle": -38, "showgrid": False, "zeroline": False,
               "tickfont": {"color": CHART_COLORS["text"], "size": 10}},
        yaxis={"showgrid": False, "zeroline": False,
               "tickfont": {"color": CHART_COLORS["muted"], "size": 10}},
        margin={"l": 125, "r": 14, "t": 14, "b": 145 if len(skills) > 8 else 90},
    ))
    return fig


def render_gauge_card(current: dict | None) -> None:
    """At-a-Glance left side: match score gauge from real analysis."""
    with st.container(border=True):
        card_header("Match Score", "Compared to Job Description")
        if not current or current.get("final_score") is None:
            st.markdown('<div class="rq-kpi">—</div>', unsafe_allow_html=True)
            empty_state("No calculable score yet. Analyze a resume against a job description with recognizable skills.")
            return
        st.plotly_chart(plotly_gauge(current["final_score"]), width="stretch",
                        config={"displayModeBar": False})
        st.markdown(
            f'<div class="rq-muted" style="text-align:center;font-size:0.78rem;">'
            f'70% skill coverage · 30% TF-IDF similarity</div>',
            unsafe_allow_html=True,
        )


def render_summary_middle(current: dict | None, timeline: list[dict]) -> None:
    """At-a-Glance middle: experience summary, top skills, relevant indicators."""
    with st.container(border=True):
        card_header("Experience & Top Skills", "Derived from your uploaded resume")
        if not current:
            empty_state("Upload and analyze a resume to see experience signals and top skills.")
            return

        if timeline:
            span = timeline[-1]["end"] - timeline[0]["start"] + 1
            st.markdown(
                f'<div class="rq-kpi" style="font-size:1.6rem;">{span} yrs</div>'
                f'<div class="rq-muted" style="font-size:0.8rem;">'
                f'{len(timeline)} date range(s) found: {timeline[0]["start"]}–'
                f'{"Present" if timeline[-1]["is_current"] else timeline[-1]["end"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="rq-muted" style="font-size:0.85rem;">Experience timeline: Not enough information</div>',
                        unsafe_allow_html=True)

        matched = current.get("matched_skills", [])
        st.markdown('<div class="rq-card-sub" style="margin-top:0.8rem;">Top matched skills</div>', unsafe_allow_html=True)
        if matched:
            pills = "".join(f'<span class="rq-pill" style="margin:2px 4px 2px 0;">{html.escape(s)}</span>' for s in matched[:8])
            st.markdown(pills, unsafe_allow_html=True)
        else:
            empty_state("No matched skills detected.")

        missing = current.get("missing_skills", [])
        if missing:
            st.caption(f"Relevant gap to address: {', '.join(missing[:3])} (from the job description)")
        st.caption("Project indicators are shown only when supported by resume content.")


def render_summary_actions(current: dict | None) -> None:
    """At-a-Glance right side: annotated PDF download and share summary actions."""
    with st.container(border=True):
        card_header("Report Actions", "Export or share verified results")
        if not current:
            empty_state("Complete an analysis to unlock report actions.")
            return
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
        pdf_bytes = generate_pdf_report(record)
        st.download_button(
            "Download Annotated PDF",
            data=pdf_bytes,
            file_name=safe_report_filename(current["resume_filename"]),
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
        with st.popover("Share Report", width="stretch"):
            st.caption("Copy this summary to share. No public link is created.")
            st.code(build_share_summary(current), language="text")
        st.caption("Scores are a project heuristic, not a commercial ATS result.")


def render_experience_timeline_card(current: dict | None, timeline: list[dict], signals: dict) -> None:
    """Experience Timeline & Signals card with timeline + 3-dimension radar."""
    with st.container(border=True):
        card_header("Experience Timeline & Signals", "Date ranges and evidence-based indicators only")
        if not current:
            empty_state("Analyze a resume to see its employment timeline and signal indicators.")
            return
        left, right = st.columns([1.45, 1])
        with left:
            if timeline:
                st.plotly_chart(plotly_timeline(timeline), width="stretch",
                                config={"displayModeBar": False})
            else:
                empty_state("Experience timeline: Not enough information (no explicit year ranges found in the resume).")
        with right:
            radar = plotly_radar(signals)
            if radar:
                st.plotly_chart(radar, width="stretch", config={"displayModeBar": False})
            else:
                empty_state("Radar signals: Not enough information (fewer than two dimensions supported by evidence).")
            for name, info in signals.items():
                st.caption(f"**{name}:** " + info["evidence"])


def render_skill_gap_card(current: dict | None, gap_rows: list[dict]) -> None:
    """Skill Gap Heatmap card using real extracted/matched skills."""
    with st.container(border=True):
        card_header("Skill Gap Heatmap", "Candidate skills vs. job requirements")
        if not current or not gap_rows:
            empty_state("No recognizable job requirements detected. Paste a detailed job description to see the heatmap.")
            return
        fig = plotly_heatmap(gap_rows)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        counts = {cat: sum(1 for r in gap_rows if r["category"] == cat) for cat in HEATMAP_CATEGORIES}
        legend = " · ".join(f"{cat}: {counts[cat]}" for cat in HEATMAP_CATEGORIES)
        st.caption(legend)
        st.caption(
            "Matched = exact skill in both. Partial Match = related alternative found (not counted in the 70/30 score). "
            "Keyword Gap = partial wording overlap. Missing = no evidence found."
        )
        with st.expander("Skill-by-skill detail", expanded=False):
            for row in gap_rows:
                st.markdown(f"**{html.escape(row['skill'])}** · `{row['category']}` — {html.escape(row['note'])}")


def render_feedback_card(current: dict | None, feedback: dict) -> None:
    """AI Feedback Loop card: original resume bullets vs. truthful revisions."""
    with st.container(border=True):
        card_header("AI Feedback Loop", "Original Resume Bullet Points → AI Suggested Revisions")
        if not current or not feedback["items"]:
            empty_state("Not enough resume bullet text detected to generate a side-by-side review.")
            return
        st.caption(feedback["quantifiable_note"])
        st.caption(f"Revision source: {feedback['source']} · Copy any suggestion using the copy icon on its code block.")
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="rq-card-sub">Original Resume Bullet Points</div>', unsafe_allow_html=True)
            for item in feedback["items"]:
                st.markdown(
                    f'<div class="rq-bullet-box"><div class="rq-bullet-label">From your resume</div>'
                    f'{html.escape(item["original"])}</div>',
                    unsafe_allow_html=True,
                )
        with right:
            st.markdown('<div class="rq-card-sub">AI Suggested Revisions</div>', unsafe_allow_html=True)
            for item in feedback["items"]:
                st.markdown('<div class="rq-bullet-label">Suggestion (no invented facts)</div>', unsafe_allow_html=True)
                st.code(item["suggested"], language="text")


def render_ats_card(checks: list[dict] | None, current: dict | None) -> None:
    """ATS Compatibility Check card with real status indicators."""
    with st.container(border=True):
        card_header("ATS Compatibility Check", "Text and layout heuristics on the uploaded PDF")
        if not current or not checks:
            empty_state("Analyze a PDF resume to run formatting and keyword checks.")
            return
        for check in checks:
            pill_class = {"pass": "rq-pill", "warning": "rq-pill-warn", "fail": "rq-pill-fail"}[check["status"]]
            fill_class = {"pass": "", "warning": "rq-fill-warning", "fail": "rq-fill-fail"}[check["status"]]
            st.markdown(
                f'<div class="rq-check-row">'
                f'<div><span style="margin-right:6px;">{check["icon"]}</span>'
                f'<b>{html.escape(check["name"])}</b></div>'
                f'<span class="{pill_class}">{check["status"].upper()}</span></div>'
                f'<div class="rq-progress"><div class="rq-fill {fill_class}" '
                f'style="width:{check["progress"]:.0f}%"></div></div>'
                f'<div class="rq-muted" style="font-size:0.78rem;margin:0.25rem 0 0.4rem 0;">'
                f'{html.escape(check["description"])}</div>',
                unsafe_allow_html=True,
            )
        st.caption("These heuristics do not guarantee compatibility with any commercial ATS.")


def render_match_insights_card(checks: list[dict] | None, current: dict | None) -> None:
    """AI Feedback Loop / Match Insights card with visual progress bars."""
    with st.container(border=True):
        card_header("AI Feedback Loop / Match Insights", "Overall match and parsing status")
        if not current or not checks:
            empty_state("No active analysis yet.")
            return
        score = current.get("final_score")
        st.markdown(
            f'<div style="display:flex;align-items:baseline;gap:0.6rem;">'
            f'<span class="rq-kpi" style="font-size:1.8rem;">'
            f'{"N/A" if score is None else f"{int(round(score))}%"}</span>'
            f'<span class="rq-muted">Overall match'
            f'{" (not calculable)" if score is None else ""}</span></div>',
            unsafe_allow_html=True,
        )
        by_name = {c["name"]: c for c in checks}
        for name in ("Header Parsing", "Table Detection", "Keyword Coverage"):
            check = by_name[name]
            fill_class = {"pass": "", "warning": "rq-fill-warning", "fail": "rq-fill-fail"}[check["status"]]
            st.markdown(
                f'<div style="margin-top:0.55rem;">'
                f'<div class="rq-muted" style="font-size:0.8rem;">{check["icon"]} {name} · '
                f'{check["progress"]:.0f}%</div>'
                f'<div class="rq-progress"><div class="rq-fill {fill_class}" '
                f'style="width:{check["progress"]:.0f}%"></div></div></div>',
                unsafe_allow_html=True,
            )
