"""Central configuration for ResumeIQ.

Loads optional key/value pairs from a local .env file (without extra
dependencies), then exposes database, scoring, and Gemini settings.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
ASSETS_DIR = BASE_DIR / "assets"
STYLE_CSS_PATH = ASSETS_DIR / "style.css"

SKILL_COVERAGE_WEIGHT = 0.70
TEXT_SIMILARITY_WEIGHT = 0.30

GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
GEMINI_MAX_CHARS = 12_000


def load_env_file(path: Path = ENV_FILE) -> None:
    """Populate os.environ from a simple .env file without overriding real env vars."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()


def get_database_url() -> str:
    """Return DATABASE_URL from the environment/.env, or an empty string."""
    return os.environ.get("DATABASE_URL", "").strip()


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from the environment/.env, or an empty string."""
    return os.environ.get("GEMINI_API_KEY", "").strip()


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    return os.environ.get("GEMINI_MODEL", "").strip() or GEMINI_DEFAULT_MODEL
