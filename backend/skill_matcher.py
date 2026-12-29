"""Curated skills dictionary and word-boundary-aware regex skill matching."""

from __future__ import annotations

import re

from backend.text_preprocessor import preprocess_text

# Canonical skill -> accepted aliases. Edit this dictionary to tailor the app.
SKILLS_DICTIONARY: dict[str, list[str]] = {
    "Python": ["Python", "Python 3"],
    "Java": ["Java"],
    "JavaScript": ["JavaScript", "JS"],
    "TypeScript": ["TypeScript", "TS"],
    "R": ["R", "R Programming", "RStudio"],
    "C": ["C", "C Programming"],
    "C++": ["C++"],
    "C#": ["C#", "C Sharp"],
    "Go": ["Go", "Golang"],
    "Rust": ["Rust"],
    "Ruby": ["Ruby"],
    "PHP": ["PHP"],
    "Swift": ["Swift"],
    "Kotlin": ["Kotlin"],
    "SQL": ["SQL"],
    "HTML": ["HTML", "HTML5"],
    "CSS": ["CSS", "CSS3"],
    "React": ["React", "React.js", "ReactJS"],
    "Angular": ["Angular", "AngularJS"],
    "Vue": ["Vue", "Vue.js"],
    "Node.js": ["Node.js", "NodeJS"],
    "Django": ["Django"],
    "Flask": ["Flask"],
    "FastAPI": ["FastAPI"],
    "Spring Boot": ["Spring Boot", "Spring"],
    ".NET": [".NET", ".NET Core", "ASP.NET"],
    "REST API": ["REST API", "RESTful API", "REST"],
    "GraphQL": ["GraphQL"],
    "Pandas": ["Pandas"],
    "NumPy": ["NumPy"],
    "SciPy": ["SciPy"],
    "Scikit-learn": ["Scikit-learn", "Sklearn"],
    "TensorFlow": ["TensorFlow"],
    "PyTorch": ["PyTorch"],
    "Keras": ["Keras"],
    "OpenCV": ["OpenCV"],
    "Spark": ["Spark", "Apache Spark", "PySpark"],
    "Hadoop": ["Hadoop"],
    "Kafka": ["Kafka", "Apache Kafka"],
    "Airflow": ["Airflow", "Apache Airflow"],
    "ETL": ["ETL", "Data Pipeline"],
    "Machine Learning": ["Machine Learning", "ML"],
    "Deep Learning": ["Deep Learning"],
    "NLP": ["NLP", "Natural Language Processing"],
    "Computer Vision": ["Computer Vision"],
    "Statistics": ["Statistics", "Statistical Analysis"],
    "A/B Testing": ["A/B Testing", "A/B Tests"],
    "Data Analysis": ["Data Analysis", "Data Analytics"],
    "Data Visualization": ["Data Visualization"],
    "Excel": ["Excel", "Microsoft Excel"],
    "Power BI": ["Power BI"],
    "Tableau": ["Tableau"],
    "Looker": ["Looker"],
    "Snowflake": ["Snowflake"],
    "BigQuery": ["BigQuery"],
    "Databricks": ["Databricks"],
    "PostgreSQL": ["PostgreSQL", "Postgres"],
    "MySQL": ["MySQL"],
    "MongoDB": ["MongoDB"],
    "SQLite": ["SQLite"],
    "SQL Server": ["SQL Server", "MSSQL"],
    "Redis": ["Redis"],
    "Elasticsearch": ["Elasticsearch"],
    "AWS": ["AWS", "Amazon Web Services"],
    "Azure": ["Azure", "Microsoft Azure"],
    "GCP": ["GCP", "Google Cloud"],
    "Docker": ["Docker"],
    "Kubernetes": ["Kubernetes", "K8s"],
    "Terraform": ["Terraform"],
    "Jenkins": ["Jenkins"],
    "CI/CD": ["CI/CD", "CI CD"],
    "Git": ["Git", "GitHub", "GitLab"],
    "Linux": ["Linux", "Unix"],
    "Microservices": ["Microservices"],
    "Agile": ["Agile"],
    "Scrum": ["Scrum"],
    "Jira": ["Jira"],
    "Figma": ["Figma"],
    "UI/UX": ["UI/UX", "UX Design"],
    "Testing": ["Testing", "Unit Testing", "Software Testing"],
    "Pytest": ["Pytest"],
    "Selenium": ["Selenium"],
    "Code Review": ["Code Review"],
    "Communication": ["Communication"],
    "Problem Solving": ["Problem Solving"],
    "Project Management": ["Project Management"],
    "Cybersecurity": ["Cybersecurity", "Security"],
    "dbt": ["dbt"],
}


def build_skill_pattern(term: str) -> re.Pattern[str] | None:
    """Compile a case-insensitive, word-boundary regex for a skill or alias.

    Lookarounds exclude word characters plus ``+``, ``#``, and ``&`` so ``R``
    does not match inside ``React`` or ``R&D`` and ``C`` does not match inside
    ``C++`` or ``C#``.
    """
    term = preprocess_text(term)
    if not term:
        return None

    parts = re.split(r"([\s-]+)", term)
    body = "".join(
        r"[\s\-]+" if re.fullmatch(r"[\s-]+", part) else re.escape(part)
        for part in parts
    )

    first, last = term[0], term[-1]
    if first.isalnum():
        # Excluding "." prevents aliases like "JS" from matching inside "Node.js".
        left = r"(?<![A-Za-z0-9_+#&.])"
    elif first == ".":
        left = r"(?<![A-Za-z0-9_.])"
    else:
        left = r"(?<![A-Za-z0-9_])"

    if last.isalnum():
        right = r"(?![A-Za-z0-9_+#&])" if len(term) == 1 else r"(?![A-Za-z_+#&])"
    elif last in "+&#":
        right = r"(?![A-Za-z_&#])"
    else:
        right = r"(?![A-Za-z0-9_+#&])"

    return re.compile(left + body + right)


# Pre-compile patterns once at import time.
_COMPILED_SKILLS: dict[str, tuple[re.Pattern[str], ...]] = {
    canonical: tuple(
        pattern
        for alias in dict.fromkeys([canonical, *aliases])
        if (pattern := build_skill_pattern(alias)) is not None
    )
    for canonical, aliases in SKILLS_DICTIONARY.items()
}


def detect_skills(text: str) -> list[str]:
    """Return unique canonical skills detected in text (case-insensitive)."""
    normalized = preprocess_text(text)
    return sorted(
        (
            canonical
            for canonical, patterns in _COMPILED_SKILLS.items()
            if any(pattern.search(normalized) for pattern in patterns)
        ),
        key=str.casefold,
    )


def match_skills(resume_text: str, job_description_text: str) -> tuple[list[str], list[str]]:
    """Return (matched_skills, missing_skills) for a resume and job description.

    Required skills are the distinct skills recognized in the job description.
    Matched skills appear in both texts; missing skills are required skills
    absent from the resume. No duplicates are returned.
    """
    required = set(detect_skills(job_description_text))
    present = set(detect_skills(resume_text))
    matched = sorted(required & present, key=str.casefold)
    missing = sorted(required - present, key=str.casefold)
    return matched, missing
