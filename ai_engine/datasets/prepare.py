"""Independent public dataset preparation pipeline for the ResumeIQ AI engine.

Downloads (explicit opt-in via --download), cleans, deduplicates, tokenizes,
standardizes skills, encodes labels, splits, and documents public datasets for
six NLP tasks. Private user resumes from PostgreSQL are NEVER read here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.skill_matcher import SKILLS_DICTIONARY, build_skill_pattern, detect_skills
from backend.text_preprocessor import preprocess_text

DATASETS_DIR = Path(__file__).resolve().parent
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"
SOURCES_PATH = DATASETS_DIR / "sources.json"
MANIFEST_PATH = DATASETS_DIR / "DATASET_MANIFEST.json"
LOG_PATH = DATASETS_DIR / "prepare.log"

MAX_DOWNLOAD_BYTES = 80 * 1024 * 1024
DOWNLOAD_TIMEOUT = 90
USER_AGENT = "ResumeIQ/1.0 (public dataset research; contact: local portfolio project)"
RANDOM_SEED = 42

TASKS = (
    "resume_classification",
    "job_description_classification",
    "skills_extraction",
    "job_role_identification",
    "resume_job_matching",
    "professional_experience_categorization",
)

ROLE_LABELS = (
    "Data Analyst",
    "Data Scientist",
    "AI Engineer",
    "Machine Learning Engineer",
    "Python Developer",
    "Full Stack Developer",
    "Software Developer",
    "Business Analyst",
    "SQL Developer",
    "ETL Developer",
)

# Ordered specific-first so "Machine Learning Engineer" is not labeled "Software Developer".
ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Machine Learning Engineer": ("machine learning engineer", "ml engineer", "machine learning specialist"),
    "AI Engineer": ("ai engineer", "artificial intelligence engineer", "applied ai", "ai research scientist"),
    "Data Scientist": ("data scientist", "data science"),
    "Data Analyst": ("data analyst", "data analytics", "analytics specialist", "business intelligence analyst", "reporting analyst"),
    "Full Stack Developer": ("full stack", "full-stack", "fullstack"),
    "Python Developer": ("python developer", "python programmer", "python engineer"),
    "SQL Developer": ("sql developer", "database developer", "database programmer"),
    "ETL Developer": ("etl developer", "etl specialist", "data warehousing specialist", "data warehouse developer", "bi developer", "data engineer"),
    "Business Analyst": ("business analyst", "business systems analyst", "systems analyst", "management analyst", "operations research analyst"),
    "Software Developer": ("software developer", "software engineer", "applications developer", "application developer", "programmer"),
}

SECTION_LABEL_MAP = {
    "Exp": "experience",
    "Edu": "education",
    "Skill": "skills",
    "Sum": "summary",
    "Obj": "objective",
    "PI": "personal_info",
    "QC": "qualifications",
}

_CONTROL_AND_PUA = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\uf8ff\ufffd]")
_TOKEN = re.compile(r"[a-z0-9]+(?:[+#./&-][a-z0-9]+)*")
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in SKILLS_DICTIONARY.items():
    for _alias in dict.fromkeys([_canonical, *_aliases]):
        if build_skill_pattern(_alias) is not None:
            _ALIAS_TO_CANONICAL[preprocess_text(_alias)] = _canonical

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
)
logger = logging.getLogger("resumeiq.datasets")


# ---------------------------------------------------------------------------
# Source registry & download
# ---------------------------------------------------------------------------

def load_sources() -> dict[str, Any]:
    """Load the registered public dataset sources."""
    return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))


def assert_public_provenance(rows: Iterable[dict[str, Any]]) -> None:
    """Fail closed if any row is not traceable to a registered public source."""
    registry = load_sources()
    if registry["policy"]["private_user_resumes_allowed"]:
        raise RuntimeError("Dataset policy must forbid private user resumes.")
    allowed = set(registry["sources"])
    for row in rows:
        source = str(row.get("provenance") or row.get("source") or "")
        if source not in allowed:
            raise ValueError(f"Unregistered or private dataset provenance: {source!r}")
        if "extracted_resume_text" in str(row.get("text", ""))[:200]:
            raise ValueError("Private ResumeIQ analysis text detected in dataset row.")


def download_source(source_id: str, sources: dict[str, Any] | None = None) -> Path | None:
    """Download one registered public source with host/size checks and SHA-256 logging."""
    registry = sources or load_sources()
    spec = registry["sources"].get(source_id)
    if not spec or not spec.get("enabled") or not spec.get("url"):
        logger.info("Skipping disabled or unconfigured source: %s", source_id)
        return None

    host = urllib.parse.urlparse(spec["url"]).hostname or ""
    if host not in registry["policy"]["allowed_download_hosts"]:
        raise ValueError(f"Download host is not allowlisted: {host}")

    target_dir = RAW_DIR / source_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / spec["filename"]
    if target.exists() and target.stat().st_size > 0:
        logger.info("Using cached raw file: %s", target)
        return target

    logger.info("Downloading %s from %s", source_id, spec["url"])
    request = urllib.request.Request(spec["url"], headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"Download for {source_id} exceeded {MAX_DOWNLOAD_BYTES} bytes")
                chunks.append(chunk)
            payload = b"".join(chunks)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Download failed for %s: %s", source_id, exc)
        return None

    target.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    logger.info("Saved %s (%s bytes, sha256=%s)", target, len(payload), digest[:16])
    return target


def download_all(sources: dict[str, Any] | None = None) -> dict[str, str]:
    """Download all enabled registered public sources; return sha256 by source."""
    registry = sources or load_sources()
    hashes: dict[str, str] = {}
    for source_id, spec in registry["sources"].items():
        path = download_source(source_id, registry)
        if path:
            hashes[source_id] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


# ---------------------------------------------------------------------------
# Reusable preprocessing primitives
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove control/Wingdings glyphs, normalize Unicode/case/punctuation."""
    if not text:
        return ""
    cleaned = _CONTROL_AND_PUA.sub(" ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return preprocess_text(cleaned)


def handle_missing(record: dict[str, Any], required_fields: tuple[str, ...]) -> dict[str, Any] | None:
    """Drop records missing essential fields; default optional metadata fields."""
    if any(not str(record.get(field) or "").strip() for field in required_fields):
        return None
    return {
        "text": str(record.get("text") or "").strip(),
        "label": str(record.get("label") or "").strip(),
        "source": str(record.get("source") or "").strip(),
        "licence": str(record.get("licence") or "").strip(),
        "provenance": str(record.get("provenance") or "").strip(),
        "metadata": record.get("metadata") or {},
    }


def deduplicate(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove exact duplicates based on normalized (text, label) pairs."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in records:
        key = hashlib.sha256(
            (clean_text(row["text"]) + "||" + clean_text(row["label"])).encode("utf-8")
        ).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique, len(records) - len(unique)


def tokenize(text: str, max_tokens: int = 400) -> list[str]:
    """Word-boundary tokenizer that keeps skill punctuation intact (C++, Node.js, CI/CD)."""
    return _TOKEN.findall(clean_text(text))[:max_tokens]


def standardize_skills(text: str) -> list[str]:
    """Map text to canonical skills from ResumeIQ's curated taxonomy."""
    return detect_skills(text)


def canonical_alias_map() -> dict[str, str]:
    """Return a copy of alias -> canonical skill mapping."""
    return dict(_ALIAS_TO_CANONICAL)


def encode_labels(labels: Iterable[str]) -> tuple[list[int], dict[str, int]]:
    """Deterministically encode string labels into integer IDs with a saved map."""
    unique = sorted({str(label) for label in labels if str(label).strip()})
    mapping = {label: index for index, label in enumerate(unique)}
    return [mapping[str(label)] for label in labels], mapping


def stratified_split(
    rows: list[dict[str, Any]],
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Split deduplicated rows into 70% train / 15% validation / 15% test.

    Uses stratification when every class has at least 3 examples; otherwise uses
    a deterministic shuffled split and records that fact honestly in metadata.
    """
    if len(rows) < 4:
        return {"train": rows, "validation": [], "test": []}, {"stratified": False, "reason": "too_few_rows"}

    labels = [str(row["label"]) for row in rows]
    counts = Counter(labels)
    can_stratify = min(counts.values()) >= 3 and len(counts) <= len(rows) // 3
    stratify = labels if can_stratify else None

    train_rows, temp_rows, train_labels, temp_labels = train_test_split(
        rows, labels, test_size=0.30, random_state=seed, stratify=stratify
    )
    val_size = 0.50 if len(temp_rows) >= 2 else 0
    if val_size:
        val_rows, test_rows, _, _ = train_test_split(
            temp_rows, temp_labels, test_size=val_size, random_state=seed,
            stratify=temp_labels if can_stratify and min(Counter(temp_labels).values()) >= 2 else None,
        )
    else:
        val_rows, test_rows = [], temp_rows

    return (
        {"train": train_rows, "validation": val_rows, "test": test_rows},
        {
            "stratified": can_stratify,
            "seed": seed,
            "split_ratios": [0.70, 0.15, 0.15],
            "class_counts": dict(counts),
        },
    )


def map_role(title_or_text: str) -> str | None:
    """Map an O*NET/HF job title to one of the 10 canonical ResumeIQ roles."""
    normalized = clean_text(title_or_text)
    for role, keywords in ROLE_KEYWORDS.items():
        if any(clean_text(keyword) in normalized for keyword in keywords):
            return role
    return None


# ---------------------------------------------------------------------------
# Public source parsers
# ---------------------------------------------------------------------------

def _raw_text(source_id: str) -> str:
    path = next(iter(sorted((RAW_DIR / source_id).glob("*.txt"))), None) if (RAW_DIR / source_id).exists() else None
    return path.read_text(encoding="utf-8", errors="replace") if path else ""


def _raw_json(source_id: str) -> Any:
    path = next(iter(sorted((RAW_DIR / source_id).glob("*.json"))), None) if (RAW_DIR / source_id).exists() else None
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def _onet_member(zip_file: zipfile.ZipFile, filename: str) -> list[dict[str, str]]:
    prefix = "db_31_1_csv/"
    candidates = [name for name in zip_file.namelist() if name.endswith("/" + filename) or name == filename]
    if not candidates:
        return []
    with zip_file.open(candidates[0]) as handle:
        return list(csv.DictReader(StringIO(handle.read().decode("utf-8-sig", errors="replace"))))


def _load_onet_tables() -> dict[str, list[dict[str, str]]]:
    zips = sorted((RAW_DIR / "onet_31_1_csv").glob("*.zip")) if (RAW_DIR / "onet_31_1_csv").exists() else []
    if not zips:
        return {}
    with zipfile.ZipFile(zips[0]) as archive:
        return {
            name: _onet_member(archive, name)
            for name in (
                "occupation_data.csv",
                "job_titles.csv",
                "essential_skills.csv",
                "software_skills.csv",
                "content_model_reference.csv",
            )
        }


def _make_row(text: str, label: str, provenance: str, licence: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "text": text,
        "label": label,
        "source": provenance,
        "licence": licence,
        "provenance": provenance,
        "metadata": metadata or {},
    }


def parse_onet(registry: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Derive job-role, JD-classification, and skills-extraction rows from O*NET."""
    out: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
    tables = _load_onet_tables()
    if not tables:
        logger.info("O*NET raw archive not present; skipping O*NET parsing.")
        return out

    licence = registry["sources"]["onet_31_1_csv"]["licence"]
    occ = tables.get("occupation_data.csv", [])
    titles = tables.get("job_titles.csv", [])
    skills = tables.get("essential_skills.csv", [])
    content = tables.get("content_model_reference.csv", [])

    title_by_soc = {row.get("O*NET-SOC Code", ""): row.get("Title", "") for row in occ}
    for row in occ:
        title = (row.get("Title") or "").strip()
        description = (row.get("Description") or "").strip()
        role = map_role(title)
        if role and description:
            out["job_description_classification"].append(
                _make_row(f"{title}. {description}", role, "onet_31_1_csv", licence,
                          {"soc": row.get("O*NET-SOC Code", ""), "title": title})
            )

    for row in titles:
        job_title = (row.get("Job Title") or "").strip()
        role = map_role(job_title)
        if role:
            out["job_role_identification"].append(
                _make_row(job_title, role, "onet_31_1_csv", licence,
                          {"soc": row.get("O*NET-SOC Code", ""), "occupation": title_by_soc.get(row.get("O*NET-SOC Code", ""), "")})
            )

    descriptions = {
        row.get("Element ID", ""): (row.get("Element Name", ""), row.get("Description", ""))
        for row in content
    }
    for row in skills + tables.get("software_skills.csv", []):
        element_name = (row.get("Element Name") or "").strip()
        element_id = row.get("Element ID", "")
        if not element_name:
            continue
        description = descriptions.get(element_id, (element_name, ""))[1]
        snippet = f"{element_name}. {description}".strip()
        canonical = standardize_skills(snippet)
        if canonical:
            out["skills_extraction"].append(
                _make_row(snippet, ", ".join(canonical), "onet_31_1_csv", licence,
                          {"soc": row.get("O*NET-SOC Code", ""), "element_name": element_name})
            )
    return out


def parse_hf_resume_seven_class(registry: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Parse Apache-2.0 line-tagged resume sentences into section categories."""
    out: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
    raw = _raw_text("hf_resume_seven_class")
    if not raw:
        return out
    licence = registry["sources"]["hf_resume_seven_class"]["licence"]
    for line in raw.splitlines():
        if "\t" not in line:
            continue
        tag, text = line.split("\t", 1)
        label = SECTION_LABEL_MAP.get(tag.strip())
        if not label:
            continue
        cleaned = clean_text(text)
        if len(cleaned) < 12:
            continue
        out["professional_experience_categorization"].append(
            _make_row(cleaned, label, "hf_resume_seven_class", licence, {"original_tag": tag.strip()})
        )
    return out


def parse_hf_resume_job_descriptions(registry: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Parse MIT structured resume/JD pairs into classification, skills, and matching rows."""
    out: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
    data = _raw_json("hf_resume_job_descriptions")
    if not isinstance(data, list):
        return out
    licence = registry["sources"]["hf_resume_job_descriptions"]["licence"]

    def _flatten(obj: Any) -> str:
        if isinstance(obj, dict):
            return " ".join(_flatten(value) for value in obj.values())
        if isinstance(obj, list):
            return " ".join(_flatten(value) for value in obj)
        return str(obj or "")

    for pair in data:
        jd = pair.get("job_description") or {}
        resume = pair.get("resume") or {}
        jd_title = str(jd.get("job_title") or "")
        role = map_role(jd_title)
        jd_text = clean_text(_flatten(jd))
        resume_text = clean_text(_flatten(resume))
        if not role or not jd_text or not resume_text:
            continue

        out["resume_classification"].append(
            _make_row(resume_text, role, "hf_resume_job_descriptions", licence, {"job_title": jd_title})
        )
        out["job_description_classification"].append(
            _make_row(jd_text, role, "hf_resume_job_descriptions", licence, {"job_title": jd_title})
        )

        required = [str(s) for s in (jd.get("required_skills") or []) if str(s).strip()]
        for skill in required:
            canonical = standardize_skills(skill)
            if canonical:
                out["skills_extraction"].append(
                    _make_row(f"Required skill: {skill}", ", ".join(canonical),
                              "hf_resume_job_descriptions", licence, {"job_title": jd_title})
                )

        present = set(standardize_skills(resume_text))
        needed = set(standardize_skills(" ".join(required)))
        if needed:
            coverage = round(100 * len(present & needed) / len(needed), 1)
            bucket = "high" if coverage >= 70 else ("medium" if coverage >= 40 else "low")
            out["resume_job_matching"].append(
                _make_row(f"RESUME: {resume_text}\nJOB DESCRIPTION: {jd_text}", bucket,
                          "hf_resume_job_descriptions", licence,
                          {"job_title": jd_title, "skill_coverage": coverage,
                           "matched": sorted(present & needed), "missing": sorted(needed - present)})
            )
    return out


def parse_local_dropins(registry: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Load user-supplied licensed CSV/JSON drop-ins for disabled sources (Kaggle, ESCO)."""
    out: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
    for source_id, spec in registry["sources"].items():
        if spec.get("enabled") or source_id not in ("kaggle_public_resumes", "esco_taxonomy"):
            continue
        folder = RAW_DIR / source_id
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.csv")):
            with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
                for row in csv.DictReader(handle):
                    text = (row.get("text") or "").strip()
                    label = (row.get("label") or "").strip()
                    if text and label:
                        out["resume_classification"].append(
                            _make_row(text, label, source_id, spec["licence"], {"file": path.name})
                        )
        for path in sorted(folder.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            items = data if isinstance(data, list) else []
            for item in items:
                if isinstance(item, dict) and item.get("text") and item.get("label"):
                    out["resume_classification"].append(
                        _make_row(str(item["text"]), str(item["label"]), source_id, spec["licence"], {"file": path.name})
                    )
    return out


# ---------------------------------------------------------------------------
# Task dataset writing & manifest
# ---------------------------------------------------------------------------

def write_task_dataset(
    task: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Clean, deduplicate, encode, split, and write one task dataset."""
    cleaned: list[dict[str, Any]] = []
    dropped_missing = 0
    for raw_row in rows:
        row = handle_missing(raw_row, ("text", "label", "source", "licence", "provenance"))
        if row is None:
            dropped_missing += 1
            continue
        row["text"] = clean_text(row["text"])
        row["label"] = clean_text(row["label"])
        if not row["text"] or not row["label"]:
            dropped_missing += 1
            continue
        cleaned.append(row)

    assert_public_provenance(cleaned)
    unique, duplicates_removed = deduplicate(cleaned)
    labels, label_map = encode_labels(row["label"] for row in unique)

    # Deterministic integer labels and tokens will be derived from the label field
    # after the split, so they survive sklearn train_test_split copy semantics.
    splits, split_info = stratified_split(unique)
    out_dir = PROCESSED_DIR / task
    out_dir.mkdir(parents=True, exist_ok=True)

    columns = ["text", "label", "label_id", "tokens", "source", "licence", "provenance", "metadata"]
    split_counts: dict[str, int] = {}
    for split_name, split_rows in splits.items():
        # Ensure every row in the split has label_id derived from its label field,
        # so the column access never fails through dict-identity issues.
        for row in split_rows:
            row["label_id"] = label_map.get(str(row["label"]), -1)
            row["tokens"] = " ".join(tokenize(row["text"])) if row.get("text") else ""
        frame = pd.DataFrame(
            [row for row in split_rows],
            columns=columns,
        )
        frame["label_id"] = frame["label_id"].fillna(-1).astype(int)
        frame["tokens"] = frame["tokens"].fillna("")
        frame.to_csv(out_dir / f"{split_name}.csv", index=False, encoding="utf-8")
        split_counts[split_name] = len(split_rows)

    # Write label_map after all splits are finalized.
    (out_dir / "label_map.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    stats = {
        "task": task,
        "rows_raw": len(rows),
        "dropped_missing_or_empty": dropped_missing,
        "duplicates_removed": duplicates_removed,
        "rows_clean": len(unique),
        "label_count": len(label_map),
        "splits": split_counts,
        "sources": sorted({row["source"] for row in unique}),
        "licences": sorted({row["licence"] for row in unique}),
        "preprocessing": [
            "control/private-use glyph removal",
            "Unicode/case/punctuation normalization (backend.text_preprocessor.preprocess_text)",
            "missing/empty field removal",
            "exact normalized (text,label) deduplication",
            "word-boundary tokenization preserving skill punctuation",
            "canonical skill standardization (SKILLS_DICTIONARY)",
            "deterministic label encoding",
            "70/15/15 split with stratification where class counts permit",
        ],
        **split_info,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Prepared %-40s rows=%-6d splits=%s", task, len(unique), split_counts)
    return stats


def prepare_all(allowed_sources: set[str] | None = None) -> dict[str, Any]:
    """Build all six task datasets from raw public sources; write global manifest."""
    registry = load_sources()
    if registry["policy"].get("private_user_resumes_allowed") is not False:
        raise RuntimeError("Refusing to prepare datasets when private user resumes are allowed.")

    parsers: list[Callable[[dict[str, Any]], dict[str, list[dict[str, Any]]]]] = [
        parse_onet,
        parse_hf_resume_seven_class,
        parse_hf_resume_job_descriptions,
        parse_local_dropins,
    ]
    combined: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
    for parser in parsers:
        result = parser(registry)
        for task in TASKS:
            combined[task].extend(result.get(task, []))

    task_stats: dict[str, Any] = {}
    for task in TASKS:
        rows = combined[task]
        if allowed_sources:
            rows = [row for row in rows if row["provenance"] in allowed_sources]
        task_stats[task] = write_task_dataset(task, rows)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy": registry["policy"],
        "sources": registry["sources"],
        "tasks": task_stats,
        "note": "All datasets originate from registered public sources. No private ResumeIQ user analyses are included.",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def report() -> None:
    """Print a concise summary of the latest dataset manifest."""
    if not MANIFEST_PATH.exists():
        print("No processed datasets yet. Run: py -m ai_engine.datasets.prepare --download --prepare")
        return
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print("ResumeIQ dataset manifest:", manifest["generated_at"])
    for task, stats in manifest["tasks"].items():
        print(f"  {task:40s} rows={stats['rows_clean']:6d} labels={stats['label_count']:3d} splits={stats['splits']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ResumeIQ public dataset preparation pipeline")
    parser.add_argument("--download", action="store_true", help="Download enabled public sources into raw/")
    parser.add_argument("--prepare", action="store_true", help="Clean and split raw sources into processed/")
    parser.add_argument("--report", action="store_true", help="Print the dataset manifest summary")
    parser.add_argument("--source", action="append", help="Limit preparation to specific registered source IDs")
    args = parser.parse_args()

    if not (args.download or args.prepare or args.report):
        args.prepare = True
        args.report = True

    if args.download:
        download_all()
    if args.prepare:
        prepare_all(set(args.source) if args.source else None)
    if args.report:
        report()


if __name__ == "__main__":
    main()
