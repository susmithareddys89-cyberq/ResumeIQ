"""Conversational follow-up assistant grounded in the current analysis context.

Chat messages and the working resume/job-description context live only in
Streamlit session state; nothing here writes to any database.
"""

from __future__ import annotations

import re

from config import GEMINI_DEFAULT_MODEL, GEMINI_MAX_CHARS, get_gemini_api_key, get_gemini_model

RULE_BASED_NOTICE = "Rule-based answer (set GEMINI_API_KEY for conversational AI chat)."

STRICT_RULES = """STRICT RULES:
- Answer only from the provided resume, job description, and analysis results.
- Never invent qualifications, work experience, certifications, achievements, or skills.
- Never claim the user has a skill that is not listed under matched skills.
- For a missing skill, say it was not found in the resume and suggest truthful ways to address it.
- Do not claim to be a commercial ATS or predict hiring outcomes.
- Keep answers short, conversational, and directly relevant to the question."""


def _format_context(context: dict) -> str:
    score = context.get("final_score")
    coverage = context.get("skill_coverage")
    return f"""Resume filename: {context.get('resume_filename', 'Not specified')}
Final match score: {'Not calculable' if score is None else f'{score:.1f}/100'}
Skill coverage: {'Not available' if coverage is None else f'{coverage:.1f}%'}
TF-IDF text similarity: {context.get('text_similarity', 0):.1f}%
Matched skills: {', '.join(context.get('matched_skills', [])) or 'None'}
Missing skills: {', '.join(context.get('missing_skills', [])) or 'None'}
Suggestions: {' | '.join(context.get('suggestions', [])) or 'None'}
Explanation: {context.get('explanation', '')}

RESUME TEXT:
{str(context.get('resume_text', ''))[:GEMINI_MAX_CHARS]}

JOB DESCRIPTION:
{str(context.get('job_description', ''))[:GEMINI_MAX_CHARS]}
"""


def answer_with_gemini(
    *,
    question: str,
    history: list[dict],
    context: dict,
    api_key: str,
    model: str,
) -> str | None:
    """Ask Gemini a grounded follow-up question; return None on any failure."""
    try:
        from google import genai
    except ImportError:
        return None

    conversation = "\n".join(
        f"{'User' if msg.get('role') == 'user' else 'Assistant'}: {msg.get('content', '')}"
        for msg in history[-8:]
    )
    prompt = (
        f"{STRICT_RULES}\n\n"
        f"Current analysis context:\n{_format_context(context)}\n\n"
        f"Recent chat:\n{conversation or '(none)'}\n\n"
        f"User question: {question}\n\nAnswer:"
    )
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model, contents=prompt)
        text = (response.text or "").strip()
    except Exception:
        return None
    return text or None


def rule_based_answer(question: str, context: dict) -> str:
    """Answer common follow-up questions truthfully from the current analysis."""
    q = question.lower().strip()
    matched: list[str] = context.get("matched_skills", [])
    missing: list[str] = context.get("missing_skills", [])
    suggestions: list[str] = context.get("suggestions", [])
    score = context.get("final_score")
    coverage = context.get("skill_coverage")
    similarity = context.get("text_similarity", 0)

    # "Do I have <skill>?" style questions must never claim an unfound skill.
    skill_query = re.search(
        r"\b(?:do i have|have i got|do i know|am i skilled in|experience with|list|claim)\b\s+(?:any\s+)?(.+)",
        q,
    )
    if skill_query and any(
        phrase in q for phrase in ("do i have", "have i got", "do i know", "am i skilled in")
    ):
        requested = skill_query.group(1).strip(" ?.")
        for skill in matched + missing:
            if skill.lower() in requested or requested in skill.lower():
                if skill in matched:
                    return f"Yes - '{skill}' was found in both your resume and the job description (matched skill)."
                return (
                    f"No - '{skill}' was not found in your resume; it is listed as a missing skill. "
                    "Only add it if you genuinely have that experience."
                )
        return (
            "I could not verify that skill from this analysis. I only report skills "
            f"detected in your resume: {', '.join(matched) or 'none'}. "
            "Configure GEMINI_API_KEY for more open-ended questions."
        )

    if any(word in q for word in ("score", "calculat", "70", "30", "formula", "weight")):
        if score is None:
            return (
                "No match score was calculated because no recognizable skills were "
                "found in the job description. The heuristic needs identifiable "
                "job requirements to produce a meaningful score. "
                + RULE_BASED_NOTICE
            )
        return (
            f"Your score is {int(round(score))}/100 = "
            f"(70% x {coverage:.1f}% skill coverage) + (30% x {similarity:.1f}% TF-IDF "
            "similarity). This is a project-defined heuristic, not a commercial ATS "
            "score or hiring prediction. " + RULE_BASED_NOTICE
        )

    if any(word in q for word in ("similar", "tfidf", "tf-idf", "cosine")):
        return (
            f"TF-IDF cosine similarity between your resume and the job description is "
            f"{similarity:.1f}%, contributing {(similarity * 0.30):.1f} of the 30 "
            "similarity points. " + RULE_BASED_NOTICE
        )

    if any(word in q for word in ("missing", "miss", "gap", "lack", "need to add", "absent")):
        if not missing:
            return "No missing skills were detected from this job description. " + RULE_BASED_NOTICE
        return (
            "Missing skills (present in the job description, not found in your resume): "
            + ", ".join(missing)
            + ". Add relevant experience only if you genuinely have it. "
            + RULE_BASED_NOTICE
        )

    if any(word in q for word in ("match", "matched", "common", "already", "have")):
        if not matched:
            return "No matched skills were detected in this analysis. " + RULE_BASED_NOTICE
        return (
            "Matched skills (found in both your resume and the job description): "
            + ", ".join(matched)
            + ". " + RULE_BASED_NOTICE
        )

    if any(word in q for word in ("suggest", "improv", "advice", "recommend", "what should i", "help")):
        if not suggestions:
            return "No suggestions are available for this analysis. " + RULE_BASED_NOTICE
        return "Based on this analysis:\n- " + "\n- ".join(suggestions[:4]) + "\n\n" + RULE_BASED_NOTICE

    if any(word in q for word in ("hello", "hi", "hey", "what can you", "help me with")):
        return (
            "Ask me about your match score, matched skills, missing skills, TF-IDF "
            "similarity, or suggestions for this analysis. "
            + RULE_BASED_NOTICE
        )

    score_fragment = (
        f"Your current score is {int(round(score))}/100; "
        if score is not None
        else "No score was calculated for this job description; "
    )
    return (
        score_fragment
        + f"{len(matched)} matched skill(s) and {len(missing)} missing skill(s). "
        "For open-ended conversational questions about your resume, configure "
        "GEMINI_API_KEY; otherwise ask about your score, matched skills, missing "
        "skills, or suggestions."
    )


def chat_response(
    *,
    question: str,
    history: list[dict],
    context: dict,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Return (answer, source) where source is 'Gemini' or 'Rule-based'."""
    key = (api_key if api_key is not None else get_gemini_api_key()).strip()
    chosen_model = (model or get_gemini_model() or GEMINI_DEFAULT_MODEL).strip()

    if key:
        answer = answer_with_gemini(
            question=question,
            history=history,
            context=context,
            api_key=key,
            model=chosen_model,
        )
        if answer:
            return answer, "Gemini"

    return rule_based_answer(question, context), "Rule-based"
