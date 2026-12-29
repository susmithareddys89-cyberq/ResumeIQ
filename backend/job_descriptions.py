"""Built-in example job descriptions for quick ResumeIQ demonstrations.

These are illustrative examples only - real requirements vary by employer.
"""

from __future__ import annotations

EXAMPLE_NOTICE = (
    "Example job description - real requirements vary by employer. "
    "Edit the text freely before analysis."
)

JOB_DESCRIPTIONS: dict[str, str] = {
    "Data Analyst": """\
Example Job Description - Data Analyst (illustrative only; real requirements vary by employer)

We are looking for a Data Analyst to turn product and operations data into clear,
actionable insights. You will work with stakeholders to define metrics, build
dashboards, and run experiments.

Responsibilities
- Write efficient SQL queries and Python scripts (Pandas, NumPy) to extract and
  clean datasets.
- Build and maintain dashboards in Tableau and Power BI.
- Design and interpret A/B tests and statistical analyses.
- Use Excel for ad-hoc reporting and data visualization.
- Version-control analysis scripts with Git and document methodology.

Required skills
- Python, SQL, Excel, Tableau or Power BI
- Statistics, A/B Testing, Data Visualization, Git
- Clear communication and problem solving

Preferred skills
- R, AWS, Docker, Apache Spark, Machine Learning, dbt
""",
    "Python Developer": """\
Example Job Description - Python Developer (illustrative only; real requirements vary by employer)

We need a Python Developer to build and maintain reliable backend services and
data-processing tools.

Responsibilities
- Develop REST APIs and backend services with Python, Django or FastAPI.
- Write clean, tested code using Pytest and participate in code review.
- Work with PostgreSQL and Redis for data storage and caching.
- Containerize applications with Docker and deploy on AWS.
- Collaborate in an Agile team using Git and Jira.

Required skills
- Python, Django or Flask or FastAPI, REST API
- PostgreSQL or MySQL, SQL, Git, Pytest, Docker
- Linux, CI/CD

Preferred skills
- AWS, Kubernetes, Terraform, Redis, Microservices, Machine Learning
""",
    "Machine Learning Engineer": """\
Example Job Description - Machine Learning Engineer (illustrative only; real requirements vary by employer)

Join our team to build, evaluate, and deploy machine learning models for
production use cases.

Responsibilities
- Train and evaluate models using Python, Scikit-learn, PyTorch or TensorFlow.
- Build reproducible data pipelines with Pandas, NumPy, Spark, and Airflow.
- Deploy and monitor models with Docker, Kubernetes, and AWS.
- Track experiments and write clear technical documentation.

Required skills
- Python, Machine Learning, Deep Learning, Scikit-learn or PyTorch
- Pandas, NumPy, Statistics, SQL, Git
- Docker, AWS

Preferred skills
- TensorFlow, NLP, Computer Vision, Spark, Airflow, Kubernetes, MLOps
""",
    "Data Engineer": """\
Example Job Description - Data Engineer (illustrative only; real requirements vary by employer)

We are hiring a Data Engineer to design reliable ETL pipelines and cloud data
platforms that power analytics across the organization.

Responsibilities
- Build and maintain ETL and data pipeline workflows with Python, SQL, and Airflow.
- Process large datasets using Apache Spark and Kafka.
- Model and optimize data warehouses in Snowflake, BigQuery, or Databricks.
- Manage infrastructure as code with Terraform and deploy on AWS or GCP.
- Ensure data quality, testing, and documentation.

Required skills
- Python, SQL, ETL, Apache Spark, Airflow
- Snowflake or BigQuery, AWS or GCP, Git, Docker

Preferred skills
- Kafka, dbt, Terraform, PostgreSQL, Kubernetes, CI/CD
""",
    "Frontend Developer": """\
Example Job Description - Frontend Developer (illustrative only; real requirements vary by employer)

We seek a Frontend Developer to build accessible, responsive web interfaces.

Responsibilities
- Build reusable UI components with React, TypeScript, HTML, and CSS.
- Integrate REST APIs and GraphQL endpoints.
- Maintain modern build tooling (Vite or Webpack) and automated tests.
- Collaborate with designers using Figma and participate in code review.

Required skills
- JavaScript, TypeScript, React, HTML, CSS
- REST API, Git, UI/UX, Testing

Preferred skills
- Next.js, Node.js, Tailwind CSS, Jest, Playwright, Accessibility
""",
    "Full Stack Developer": """\
Example Job Description - Full Stack Developer (illustrative only; real requirements vary by employer)

We are looking for a Full Stack Developer to deliver end-to-end web features.

Responsibilities
- Develop responsive frontends with React, JavaScript, HTML, and CSS.
- Build backend APIs with Node.js (Express) or Django and PostgreSQL.
- Containerize services with Docker and deploy to AWS.
- Write unit tests, review code, and document APIs.

Required skills
- JavaScript, React, Node.js or Python, SQL, PostgreSQL
- REST API, Git, HTML, CSS, Docker

Preferred skills
- TypeScript, AWS, CI/CD, Redis, GraphQL, Testing, Microservices
""",
    "DevOps Engineer": """\
Example Job Description - DevOps Engineer (illustrative only; real requirements vary by employer)

We need a DevOps Engineer to automate deployments and keep cloud infrastructure
reliable and secure.

Responsibilities
- Build CI/CD pipelines with GitHub Actions or Jenkins.
- Manage containers with Docker and orchestration with Kubernetes.
- Provision infrastructure with Terraform on AWS or Azure.
- Monitor services, manage Linux servers, and support incident response.

Required skills
- Docker, Kubernetes, Terraform, CI/CD, Linux
- AWS or Azure, Git, Bash, Jenkins or GitHub Actions

Preferred skills
- Ansible, Nginx, Python, Prometheus, Cybersecurity, Microservices
""",
    "Business Analyst": """\
Example Job Description - Business Analyst (illustrative only; real requirements vary by employer)

We are looking for a Business Analyst to translate business needs into clear
requirements and data-driven recommendations.

Responsibilities
- Gather and document requirements with stakeholders using Jira and Confluence.
- Analyze processes and KPIs with Excel, SQL, and data visualization tools.
- Support Agile planning, user stories, and acceptance criteria.
- Present findings and recommendations to non-technical audiences.

Required skills
- Excel, SQL, Data Analysis, Data Visualization, Agile, Jira
- Communication, Problem Solving, Stakeholder Management

Preferred skills
- Power BI, Tableau, Scrum, Project Management, Python
""",
}


def find_example_description(job_title: str) -> tuple[str, str] | None:
    """Return (canonical_title, example_description) for a case-insensitive match."""
    cleaned = job_title.strip().casefold()
    for title, description in JOB_DESCRIPTIONS.items():
        if title.casefold() == cleaned:
            return title, description
    return None
