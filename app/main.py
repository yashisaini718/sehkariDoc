import os
import shutil
import uuid
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import time
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import settings
from app.db.database import get_db, init_db, DocumentRecord
from app.db.vector_store import vector_store_instance
from app.graph.workflow import run_document_pipeline
from app.utils.llm_client import call_llm_qa, start_token_tracking, finish_token_tracking
from app.utils.logger import get_logger

logger = get_logger("app.api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="Production Multi-Agent Hindi & Bilingual Government Document Processing, Policy Conflict Cross-Referencing & Governance System",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    try:
        response = await call_next(request)
    except Exception as exc:
        elapsed_ms = round((time.time() - start) * 1000, 1)
        logger.exception("[API] %s %s -> EXCEPTION (%sms): %s", request.method, request.url.path, elapsed_ms, exc)
        raise
    elapsed_ms = round((time.time() - start) * 1000, 1)
    logger.info("[API] %s %s -> %s (%sms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response

# Pydantic Schemas
class ApprovalRequest(BaseModel):
    approval_status: str  # APPROVED, REJECTED, MODIFIED
    officer_comments: Optional[str] = None
    modified_metadata: Optional[Dict[str, Any]] = None

class QARequest(BaseModel):
    question: str

class QAResponse(BaseModel):
    document_id: str
    question: str
    answer: str

@app.get("/")
def root():
    return {
        "status": "online",
        "service": settings.APP_NAME,
        "version": "1.0.0",
        "docs_url": "/docs",
        "supported_languages": ["Hindi (Devanagari)", "English (Bilingual)"]
    }

@app.post("/api/v1/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Ingests official PDF/Image document, triggers the 6-agent LangGraph pipeline,
    and returns full state including classification, policy analysis, summary, and tasks.
    """
    doc_id = str(uuid.uuid4())[:8]
    ext = Path(file.filename).suffix.lower()
    saved_filename = f"{doc_id}_{file.filename}"
    saved_path = os.path.join(settings.UPLOAD_DIR, saved_filename)

    # Save uploaded file
    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Execute LangGraph Multi-Agent Pipeline
        pipeline_result = run_document_pipeline(
            file_path=saved_path,
            file_name=file.filename,
            file_type=file.content_type or ext,
            document_id=doc_id
        )
        return {
            "success": True,
            "document_id": doc_id,
            "data": pipeline_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {str(e)}")

@app.get("/api/v1/documents")
def list_documents(db: Session = Depends(get_db)):
    """
    Retrieves list of all processed documents from SQLite database.
    """
    docs = db.query(DocumentRecord).order_by(DocumentRecord.created_at.desc()).all()
    results = []
    for d in docs:
        results.append({
            "id": d.id,
            "file_name": d.file_name,
            "document_type": d.document_type,
            "issuing_authority": d.issuing_authority,
            "reference_number": d.reference_number,
            "date_of_issue": d.date_of_issue,
            "subject": d.subject,
            "policy_status": d.policy_status,
            "overall_confidence": d.overall_confidence,
            "requires_human_review": d.requires_human_review,
            "approval_status": d.approval_status,
            "created_at": d.created_at.strftime("%Y-%m-%d %H:%M") if d.created_at else None
        })
    return {"documents": results}

@app.get("/api/v1/documents/{doc_id}")
def get_document_detail(doc_id: str, db: Session = Depends(get_db)):
    """
    Retrieves full details, extracted tasks, logs, and summaries of a specific document.
    """
    doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return {
        "id": doc.id,
        "file_name": doc.file_name,
        "file_path": doc.file_path,
        "document_type": doc.document_type,
        "issuing_authority": doc.issuing_authority,
        "reference_number": doc.reference_number,
        "date_of_issue": doc.date_of_issue,
        "effective_date": doc.effective_date,
        "subject": doc.subject,
        "raw_text": doc.raw_text,
        "cleaned_text": doc.cleaned_text,
        "summary_hindi": doc.summary_hindi,
        "summary_english": doc.summary_english,
        "policy_status": doc.policy_status,
        "policy_conflict_details": doc.policy_conflict_details,
        "overall_confidence": doc.overall_confidence,
        "requires_human_review": doc.requires_human_review,
        "approval_status": doc.approval_status,
        "officer_comments": doc.officer_comments,
        "extracted_entities": doc.extracted_entities or {},
        "actionable_tasks": doc.actionable_tasks or [],
        "vision_metrics": doc.vision_metrics or {},
        "logs": doc.logs or [],
        "created_at": doc.created_at.strftime("%Y-%m-%d %H:%M:%S") if doc.created_at else None
    }

@app.post("/api/v1/documents/{doc_id}/approve")
def submit_approval(
    doc_id: str,
    payload: ApprovalRequest,
    db: Session = Depends(get_db)
):
    """
    Officer Human-In-The-Loop (HITL) approval endpoint.
    """
    doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    doc.approval_status = payload.approval_status
    doc.officer_comments = payload.officer_comments
    doc.requires_human_review = False if payload.approval_status == "APPROVED" else doc.requires_human_review

    if payload.modified_metadata:
        if "subject" in payload.modified_metadata:
            doc.subject = payload.modified_metadata["subject"]
        if "reference_number" in payload.modified_metadata:
            doc.reference_number = payload.modified_metadata["reference_number"]
        if "issuing_authority" in payload.modified_metadata:
            doc.issuing_authority = payload.modified_metadata["issuing_authority"]

    db.commit()
    return {
        "success": True,
        "message": f"Document {doc_id} marked as {payload.approval_status}",
        "approval_status": doc.approval_status
    }

@app.post("/api/v1/documents/{doc_id}/qa", response_model=QAResponse)
def document_qa(
    doc_id: str,
    payload: QARequest,
    db: Session = Depends(get_db)
):
    """
    Multi-turn RAG-backed Q&A against the specific processed document.
    """
    doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    context = (
        f"Document Type: {doc.document_type}\n"
        f"Issuing Authority: {doc.issuing_authority}\n"
        f"Reference Number: {doc.reference_number}\n"
        f"Date: {doc.date_of_issue}\n"
        f"Subject: {doc.subject}\n\n"
        f"Document Content:\n{doc.cleaned_text}\n\n"
        f"Extracted Tasks:\n{doc.actionable_tasks}"
    )

    start_token_tracking()
    try:
        answer = call_llm_qa(context=context, question=payload.question)
    finally:
        token_usage = finish_token_tracking()
    logger.info(
        "[API][QA][%s] tokens: input=%d, output=%d, total=%d",
        doc_id,
        token_usage["input_tokens"],
        token_usage["output_tokens"],
        token_usage["total_tokens"],
    )

    return QAResponse(
        document_id=doc_id,
        question=payload.question,
        answer=answer
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
