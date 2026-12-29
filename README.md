# ResumeIQ – AI Resume Analyzer

A final-year academic / portfolio project: a premium dark-dashboard Streamlit web app that compares a PDF resume with a specific job description, calculates a transparent **match score out of 100**, lists **matched** and **missing** skills, generates short **AI-assisted suggestions**, saves analysis records in **PostgreSQL**, and downloads an **annotated PDF report**.

> **Scope & honesty:** ResumeIQ is a resume-to-job-description comparison tool, **not** a real commercial Applicant Tracking System (ATS). The score is a project-defined heuristic — `(70% × Skill Coverage) + (30% × TF-IDF Text Similarity)` — and is **not** a prediction of hiring success. Suggestions never invent qualifications, work experience, certifications, or achievements.

---

## Features (exact scope)

1. Upload a resume as a PDF (PDF only, validated).
2. Enter a job title or choose a built-in example title to auto-fill an example job description (editable and clearly labeled as an example); custom titles prompt you to paste a description.
3. Extract and clean text from all PDF pages with `pdfplumber`.
4. Compare the resume against the job description.
5. Generate a transparent match score out of 100.
6. Display matched skills.
7. Display missing skills.
8. Generate short AI suggestions (Gemini optional, rule-based fallback).
9. Save analysis records in PostgreSQL.
10. Download a PDF analysis report (ReportLab).
11. View previous analyses and delete an analysis with its related records.
12. Ask follow-up questions in the in-session chat assistant (no chat messages saved to the database).
13. Explore a dark SaaS dashboard with a real match-score gauge, experience timeline, evidence-based signal radar, skill-gap heatmap, original-vs-revised bullet feedback, ATS formatting checks, and saved report downloads.
14. Optionally create a tailored resume draft from selected resume details, edit it in the browser, and download it as PDF or DOCX (session-only, never saved to the database).

---

## Project structure

```text
ResumeIQ/
├── app.py                         # Dark SaaS dashboard Streamlit UI
├── requirements.txt
├── config.py                      # .env loading, weights, settings
├── .env                           # Local secrets (git-ignored, never commit)
├── .env.example                   # Template for environment variables
├── .streamlit/config.toml         # Skips first-run email prompt/telemetry
├── .gitignore
├── README.md
├── backend/
│   ├── chat_assistant.py          # Session-only grounded follow-up chat (Gemini + fallback)
│   ├── dashboard_analytics.py     # Evidence-based timeline, signals, skill gaps, ATS checks
│   ├── job_descriptions.py        # Built-in example job descriptions by title
│   ├── pdf_extractor.py           # pdfplumber extraction, PDF diagnostics + upload validation
│   ├── text_preprocessor.py       # Case/whitespace/punctuation normalization
│   ├── skill_matcher.py           # Curated skills dictionary + word-boundary regex
│   ├── similarity_engine.py       # TF-IDF + cosine similarity (0-100%)
│   ├── scoring_engine.py          # 70/30 final score + analysis orchestration
│   ├── ai_suggestions.py          # Gemini API + truthful rule-based fallback
│   ├── report_generator.py        # ReportLab annotated PDF report
│   ├── resume_builder.py          # Truthful draft tailoring + PDF/DOCX exports
│   ├── resume_builder_ui.py       # Session-only draft builder UI
│   └── ui_components.py           # Reusable dashboard cards and Plotly charts
├── database/
│   ├── connection.py              # SQLAlchemy PostgreSQL engine/sessions
│   ├── models.py                  # analyses, matched_skills, missing_skills, suggestions
│   └── operations.py              # Save, retrieve, delete (cascading)
├── assets/
│   ├── style.css                  # Premium dark navy/emerald dashboard theme
│   └── reference_dashboard.png    # Visual design reference
└── tests/
    ├── test_pdf_extractor.py      # Valid/invalid/corrupted PDFs + PDF report
    ├── test_skill_matcher.py      # Detection, aliases, duplicates, R vs React
    ├── test_scoring_engine.py     # TF-IDF, final score, Gemini fallback
    ├── test_resume_builder.py     # Truthful drafts, fact guard, PDF/DOCX, session UI
    └── test_database.py           # Schema, config, PostgreSQL CRUD
```

---

## Development setup (Windows 10/11 + PowerShell + VS Code)

### 1. Create the virtual environment and install dependencies

```powershell
cd "C:\path\to\ResumeIQ"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process Bypass` first.

### 2. Configure PostgreSQL

Install PostgreSQL (https://www.postgresql.org/download/windows/), then create the database:

```powershell
psql -U postgres -c "CREATE DATABASE resumeiq;"
```

Copy the environment template and fill in your own credentials:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `DATABASE_URL` in `.env`:

```env
DATABASE_URL=postgresql+psycopg://username:password@localhost:5432/resumeiq
```

Never commit `.env` or hardcode passwords/API keys in source code.

*No local PostgreSQL installed?* A temporary local instance can be started for development with `pgserver` (see the testing section below); its URI can be placed in `.env` and its data folder `.local_pgdata/` is git-ignored.

### 3. Create the tables

```powershell
py -c "from database.connection import init_db; init_db(); print('Tables created')"
```

The app also calls `init_db()` automatically before saving an analysis.

### 4. Run the app

```powershell
streamlit run app.py
```

Open `http://localhost:8501`. Upload a text-based PDF resume, paste a job description, and click **Analyze Resume**.

### 5. Run the tests

```powershell
py -m unittest discover -s tests -v
```

To also run the live PostgreSQL CRUD integration tests:

```powershell
$env:RUN_PG_TESTS = "1"
py -m unittest discover -s tests -v
```

On a machine without a local PostgreSQL service, you can use an ephemeral test instance (development-only helper, not part of `requirements.txt`):

```powershell
py -m pip install pgserver
py -c "import os, tempfile, pgserver, unittest; db = pgserver.get_server(tempfile.mkdtemp()); os.environ['DATABASE_URL'] = db.get_uri().replace('postgresql://', 'postgresql+psycopg://'); os.environ['RUN_PG_TESTS'] = '1'; assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover('tests')).wasSuccessful(); db.cleanup()"
```

---

## Job description lookup (examples)

Enter a built-in job title (for example `Data Analyst` or `Python Developer`) or choose one from the **Load a built-in example job title** dropdown to automatically fill the job description box with a sample posting for that role. The text is editable before analysis and labeled as an **example**, since real requirements vary by employer. If you enter a title that is not in the built-in list, the app asks you to paste the job description, and any previously loaded example text is cleared so it cannot be analyzed for the wrong role.

---

## Scoring formula (transparent)

All text is normalized (Unicode NFKC, lowercasing, whitespace collapse, and punctuation normalization that preserves `+`, `#`, `.`, `&`, `/`, `-` for skills like `C++`, `C#`, `.NET`, `Node.js`, `R&D`).

- **Required skills** = distinct skills recognized in the job description via curated word-boundary regexes (`backend/skill_matcher.py`). `R` never matches inside `React` or `R&D`; `C` never matches inside `C++` or `C#`.
- **Skill Coverage (%)** = `(matched required skills / total required skills) × 100`.
- **Text Similarity (%)** = `cosine_similarity` of TF-IDF vectors (`ngram_range=(1, 2)`, English stop words) × 100.
- **Final Score** = `(0.70 × Skill Coverage) + (0.30 × Text Similarity)`.

Example: Skill Coverage = 80, Text Similarity = 70 → `(80 × 0.70) + (70 × 0.30) = 77/100`.

If no required skills are detected in the job description, **no score is displayed** and the app explains that the score cannot be meaningfully calculated without identifiable job requirements.

---

## Optional Gemini API suggestions

The app works fully **without** a Gemini API key using a truthful rule-based suggestion engine.

To enable Gemini:

```powershell
py -m pip install google-genai
$env:GEMINI_API_KEY = "your-api-key"
streamlit run app.py
```

Or set `GEMINI_API_KEY` (and optional `GEMINI_MODEL`, default `gemini-2.5-flash`) in `.env`. If the key is missing, the SDK is unavailable, or an API call fails, ResumeIQ automatically falls back to rule-based suggestions. The prompt explicitly forbids inventing qualifications, experience, certifications, or achievements.

---

## Chat assistant (session-only)

After an analysis, use **st.chat_input** under **Chat Assistant** to ask about your score, matched skills, missing skills, similarity, or suggestions. Answers are grounded in the current analysis context kept in Streamlit session state only; chat messages and the working resume text are never written to any chat table or SQLite database. The assistant never claims you have a skill that was not found in your resume. With `GEMINI_API_KEY` set it uses Gemini for conversational answers; otherwise it provides truthful rule-based answers and notes that conversational AI chat requires a Gemini API key. **Reset App / Clear Chat**, starting a new analysis, or deleting the displayed analysis clears the chat and in-memory context.

---

## Optional tailored resume builder (session-only)

After an analysis, click **Create tailored resume** (Analysis results or Dashboard actions). The builder:

- Shows a clear notice that the output is an **editable draft that must be reviewed** by you.
- Lists every line extracted from your uploaded resume so you can choose which existing details to include, and lets you add or correct contact details, education, certifications, and other details for this session only.
- Orders and labels sections to fit the job description while keeping facts strictly within your selected resume lines and user-provided details. When `GEMINI_API_KEY` is configured, Gemini can tailor wording; a fact-boundary check rejects any invented year, percentage, or missing skill and falls back to the basic template. Without an API key, the app explains that AI generation requires a key and offers the template-based draft.
- Flags important missing information (name, contact details, employment dates, education) and marks it clearly as `[Add details]` rather than inventing it.
- Lets you edit the generated draft in a text area before downloading it as **PDF** (ReportLab) or **DOCX** (python-docx).

The draft and your session inputs live only in Streamlit session state; no new tables or columns are added to the database, and generated resume content is never saved to PostgreSQL.

---

## PostgreSQL schema

| Table | Columns |
| --- | --- |
| `analyses` | `id` (PK), `resume_filename`, `job_description`, `extracted_resume_text`, `match_score`, `skill_coverage`, `text_similarity`, `created_at` |
| `matched_skills` | `id` (PK), `analysis_id` (FK → `analyses.id` ON DELETE CASCADE), `skill_name` |
| `missing_skills` | `id` (PK), `analysis_id` (FK → `analyses.id` ON DELETE CASCADE), `skill_name` |
| `suggestions` | `id` (PK), `analysis_id` (FK → `analyses.id` ON DELETE CASCADE), `suggestion_text` |

Deleting one `analyses` row cascades to all three child tables. Connection parameters come only from `DATABASE_URL` (environment variable or `.env`), never hardcoded.

---

## PDF report

Generated with ReportLab and downloaded from the **Download PDF Report** / **Download Annotated PDF** buttons. Contains resume filename, analysis date, final match score, skill coverage, text similarity, job description, annotated matched and missing skills, AI suggestions, PDF formatting signals when available, and the heuristic disclaimer.

---

## Dashboard views

The dark navigation sidebar switches between **Dashboard** (match gauge, experience timeline & signals, skill gap heatmap, AI feedback loop, ATS checks, match insights, chat), **Analysis** (PDF upload, job title lookup, results), **My Resumes** (saved PostgreSQL history and deletion), **Job Postings** (built-in example descriptions), **Reports** (annotated PDF downloads), and **Settings** (configuration status and reset). A **Light appearance** toggle is available in the sidebar.

All charts, timeline entries, radar signals, heatmap categories, bullet revisions, and ATS checks are derived strictly from the real uploaded PDF and the current analysis. When there is insufficient evidence, the UI states **Not enough information** instead of inventing experience, metrics, or qualifications.

---

## Deployment (GitHub + Streamlit Cloud + Cloud PostgreSQL)

1. **GitHub:** commit only source files — `.env`, `.local_pgdata/`, and `.streamlit/secrets.toml` are ignored by `.gitignore`. Do not commit secrets or generated PDFs.

   ```powershell
   git init -b main
   git add .
   git commit -m "Initial ResumeIQ implementation"
   git remote add origin https://github.com/<your-username>/ResumeIQ.git
   git push -u origin main
   ```
2. **Cloud PostgreSQL:** create a free PostgreSQL database (e.g. Neon, Supabase, Render) and copy its connection string in SQLAlchemy format:
   `postgresql+psycopg://user:password@host:5432/dbname?sslmode=require`
3. **Streamlit Cloud:** deploy the repository with `app.py` as the entry point, then add secrets in **App settings → Secrets** (`TOML` format):

   ```toml
   DATABASE_URL = "postgresql+psycopg://user:password@host:5432/dbname?sslmode=require"
   GEMINI_API_KEY = "optional-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```

4. **Dependencies:** Streamlit Cloud installs `requirements.txt` automatically. Tables are created on first analysis via `init_db()`.

---

## Tech stack

Python · Streamlit · Plotly · pdfplumber · Scikit-learn · Regex · Pandas · NumPy · PostgreSQL · SQLAlchemy · psycopg · ReportLab · python-docx · Gemini API (optional)
