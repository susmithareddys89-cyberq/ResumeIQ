"""PostgreSQL connection management using SQLAlchemy and psycopg."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from config import get_database_url


class DatabaseConfigError(RuntimeError):
    """Raised when PostgreSQL is not configured correctly."""


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create (once) and return the PostgreSQL SQLAlchemy engine."""
    url = get_database_url()
    if not url:
        raise DatabaseConfigError(
            "DATABASE_URL is not set. Copy .env.example to .env and configure "
            "your PostgreSQL connection string."
        )
    if not (url.startswith("postgresql+psycopg://") or url.startswith("postgresql://")):
        raise DatabaseConfigError(
            "ResumeIQ requires PostgreSQL. Use a URL like "
            "postgresql+psycopg://username:password@localhost:5432/resumeiq"
        )
    return create_engine(url, pool_pre_ping=True)


def reset_engine() -> None:
    """Clear the cached engine (useful when changing DATABASE_URL in tests)."""
    get_engine.cache_clear()


@contextmanager
def get_session() -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session."""
    session_factory = sessionmaker(
        bind=get_engine(), autoflush=False, autocommit=False, expire_on_commit=False
    )
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Create the analyses, matched_skills, missing_skills, and suggestions tables."""
    from database.models import Base

    Base.metadata.create_all(bind=get_engine())
