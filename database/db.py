"""
Database engine/session setup. Uses SQLite for the prototype
(Section 17); swapping DATABASE_URL to a PostgreSQL DSN is enough to
move to production without touching the ORM models.
"""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./cyber_defense.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
