from datetime import datetime, timezone
from typing import Generator
import json
from sqlalchemy import create_engine, Column, String, Float, Boolean, DateTime, Text, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from app.config import settings

engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_utc_now():
    return datetime.now(timezone.utc)

class DocumentRecord(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, index=True)
    file_name = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    file_type = Column(String, default="application/pdf")

    # Metadata
    document_type = Column(String, default="परिपत्र / Circular")
    issuing_authority = Column(String, default="Unknown Authority")
    reference_number = Column(String, default="N/A", index=True)
    date_of_issue = Column(String, nullable=True)
    effective_date = Column(String, nullable=True)
    subject = Column(Text, default="")

    # Text & Summaries
    raw_text = Column(Text, default="")
    cleaned_text = Column(Text, default="")
    summary_hindi = Column(Text, default="")
    summary_english = Column(Text, default="")

    # Policy & Governance
    policy_status = Column(String, default="NEW_POLICY")
    policy_conflict_details = Column(Text, nullable=True)
    overall_confidence = Column(Float, default=1.0)
    requires_human_review = Column(Boolean, default=False)
    approval_status = Column(String, default="PENDING")  # PENDING, APPROVED, REJECTED, MODIFIED
    officer_comments = Column(Text, nullable=True)

    # Structured JSON Fields
    extracted_entities = Column(JSON, default=dict)
    actionable_tasks = Column(JSON, default=list)
    vision_metrics = Column(JSON, default=dict)
    logs = Column(JSON, default=list)

    # Timestamps
    created_at = Column(DateTime, default=get_utc_now)
    updated_at = Column(DateTime, default=get_utc_now, onupdate=get_utc_now)

def init_db():
    Base.metadata.create_all(bind=engine)

# Auto-initialize tables
init_db()

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
