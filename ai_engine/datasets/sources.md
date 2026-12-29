# ResumeIQ — Dataset Sources, Licences & Preprocessing Documentation (Phase 2)

All datasets used by the AI engine come from **registered public sources** listed in `sources.json`.
Raw downloads live in `ai_engine/datasets/raw/<source_id>/` and processed splits live in
`ai_engine/datasets/processed/<task>/`. Both directories are git-ignored; the generated
`DATASET_MANIFEST.json` records exact row counts, splits, hashes, and preprocessing steps.

## Consent & privacy policy
- `policy.private_user_resumes_allowed = false` in `sources.json`.
- ResumeIQ's PostgreSQL `analyses.extracted_resume_text`, uploaded PDFs, edited drafts, and chat messages are **never** included in any training or validation dataset without explicit, separate user consent.
- `assert_public_provenance()` in `prepare.py` fails closed if any processed row is not traceable to a registered public source.
- Download hosts are allowlisted (`www.onetcenter.org`, `huggingface.co`), downloads have a size cap and SHA-256 logging.

## Registered sources

| Source ID | Provider | URL | Licence | Access | Tasks |
|---|---|---|---|---|---|
| `onet_31_1_csv` | O*NET Resource Center (US Department of Labor), release 31.1 | `https://www.onetcenter.org/dl_files/database/db_31_1_csv.zip` | Public domain (US Government work) | Direct public download (enabled) | `job_description_classification`, `job_role_identification`, `skills_extraction` |
| `hf_resume_seven_class` | Hugging Face `ganchengguang/resume_seven_class` (derived from Kaggle `oo7kartik/resume-text-batch`; paper arXiv:2208.03219) | `https://huggingface.co/datasets/ganchengguang/resume_seven_class/resolve/main/resume.txt` | Apache-2.0 | Direct public download (enabled) | `professional_experience_categorization` |
| `hf_resume_job_descriptions` | Hugging Face `harinathreddy0035/resume_job-descriptions` | `https://huggingface.co/datasets/harinathreddy0035/resume_job-descriptions/resolve/main/data.json` | MIT | Direct public download (enabled) | `resume_classification`, `job_description_classification`, `skills_extraction`, `resume_job_matching` |
| `kaggle_public_resumes` | Kaggle public resume/JD datasets | Manual | Dataset-specific — verify the Kaggle licence page before use | Disabled; place licensed `text,label` CSV/JSON in `raw/kaggle_public_resumes/` | `resume_classification`, `resume_job_matching` |
| `esco_taxonomy` | European Commission ESCO | Manual | CC BY 4.0 | Disabled; place ESCO skill/occupation CSV exports in `raw/esco_taxonomy/` | `skills_extraction`, `job_role_identification` |

Sources with missing/unverified licences (for example, datasets without a declared licence on Hugging Face) are deliberately **not** registered.

## Tasks and label provenance

1. **`resume_classification`** — Structured resume text from `hf_resume_job_descriptions` labeled with the target job title mapped to one of 10 canonical ResumeIQ roles (`Data Analyst`, `Data Scientist`, `AI Engineer`, `Machine Learning Engineer`, `Python Developer`, `Full Stack Developer`, `Software Developer`, `Business Analyst`, `SQL Developer`, `ETL Developer`). Unmapped titles are excluded rather than guessed.
2. **`job_description_classification`** — O*NET `occupation_data.csv` (title + official occupation description) and `hf_resume_job_descriptions` job descriptions, labeled by the role mapping applied to the authoritative O*NET/HF occupation title.
3. **`skills_extraction`** — O*NET `essential_skills.csv` + `software_skills.csv` + `content_model_reference.csv`, and HF `required_skills` annotations. Text is standardized via ResumeIQ's curated `SKILLS_DICTIONARY`; the label is the comma-separated list of canonical skills present. Rows with no recognized canonical skill are dropped.
4. **`job_role_identification`** — O*NET `job_titles.csv` (54,295 real job titles mapped to O*NET-SOC occupations), filtered to titles that map unambiguously to the 10 canonical roles.
5. **`resume_job_matching`** — `hf_resume_job_descriptions` paired resumes and JDs. Labels (`high` ≥ 70%, `medium` ≥ 40%, `low` otherwise) are **derived transparently** from canonical skill coverage using `backend.skill_matcher.detect_skills`; the exact coverage and matched/missing lists are preserved in `metadata`. These are heuristic labels, not employer decisions.
6. **`professional_experience_categorization`** — Apache-2.0 `resume_seven_class` tagged sentences: `Exp→experience`, `Edu→education`, `Skill→skills`, `Sum→summary`, `Obj→objective`, `PI→personal_info`, `QC→qualifications`.

**Role mapping honesty:** `ROLE_KEYWORDS` in `prepare.py` is an explicit, documented keyword-to-role rule applied to authoritative public occupation/job titles. It is a weak-supervision mapping, not a human-annotated gold label set. Classifier metrics in Phase 5 will be reported on these processed splits with that caveat.

## Preprocessing steps (applied to every task)
1. Remove NULL/control/Wingdings private-use glyphs (`[\ue000-\uf8ff]`) and repair whitespace.
2. Normalize Unicode (NFKC), case, and punctuation via `backend.text_preprocessor.preprocess_text` while preserving `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`.
3. Drop rows missing required fields (`text`, `label`, `source`, `licence`, `provenance`) or empty after cleaning.
4. Remove exact duplicates on normalized `(text, label)` hash.
5. Word-boundary tokenization preserving skill punctuation (`tokenize()`).
6. Standardize skill mentions to canonical names using `SKILLS_DICTIONARY` aliases (`standardize_skills()`).
7. Deterministic sorted label → integer encoding saved in `processed/<task>/label_map.json`.
8. Stratified 70% train / 15% validation / 15% test split (falls back to deterministic non-stratified split when any class has fewer than 3 examples; recorded in `manifest.json`).

## Reproduce (Windows PowerShell)
```powershell
cd "C:\path\to\ResumeIQ"
py -m ai_engine.datasets.prepare --download --prepare --report
```
Inspect `ai_engine/datasets/DATASET_MANIFEST.json` for exact counts, licences, splits, and generation timestamp.

## Known limitations
- Real labeled resume-to-role examples in the public HF set are small (28 pairs); O*NET supplies large authoritative job-title/JD and occupation-skill coverage, but resume classification training data remains limited. Phase 5 will train only where sufficient real data exists and will report real metrics — never fabricated scores.
- `Kaggle` requires `kaggle.json` credentials and per-dataset licence verification; `ESCO` exports require manual download from the ESCO portal. Both pipelines accept licensed local files without changing code.
