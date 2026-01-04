"""Database engine and session management."""

from __future__ import annotations

import os

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_DB_URL = "sqlite:///rlrs.db"


def get_database_url() -> str:
    return os.getenv("RLRS_DB_URL", DEFAULT_DB_URL)


def get_engine(url: str | None = None):
    db_url = url or get_database_url()
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    return create_engine(db_url, future=True, echo=False, connect_args=connect_args)


def get_sessionmaker(url: str | None = None) -> sessionmaker:
    return sessionmaker(autocommit=False, autoflush=False, bind=get_engine(url), future=True)


def get_session(url: str | None = None) -> Session:
    return get_sessionmaker(url)()


SessionLocal = get_sessionmaker()
