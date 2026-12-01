"""Database engine, declarative base, and FastAPI session dependency.

Supports SQLite for local smoke tests and Supabase PostgreSQL
(``postgresql+psycopg2://``) for the application database.
"""

from collections.abc import Generator

from fastapi import Request
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or Supabase PostgreSQL."""
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        # Supabase/PgBouncer closes idle connections; recycle before that.
        pool_recycle=280 if not is_sqlite else -1,
    )

    if is_sqlite:
        # SQLite disables foreign-key enforcement by default per connection.
        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to the given SQLAlchemy engine."""
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


default_engine = create_db_engine(get_settings().database_url)
SessionLocal = create_session_factory(default_engine)


def get_db(request: Request) -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session from app state and ensure it closes."""
    session_factory = getattr(request.app.state, "session_factory", SessionLocal)
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
