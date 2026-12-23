import time
from datetime import datetime
from typing import Dict, Any, List
from app.agents.state import AgentState
from app.config import settings
from app.db.database import SessionLocal, DocumentRecord
from app.db.vector_store import vector_store_instance

def governance_agent(state: AgentState) -> Dict[str, Any]:
    """
    Agent 6: HITL Safeguard & Confidence Routing Agent
    - Evaluates composite pipeline confidence score
    - Evaluates policy conflict severity and metadata completeness
    - Routes to Streamlit HITL Approval Queue if confidence < 80% or conflict detected
    - Automatically persists final validated state to SQLite and ChromaDB
    """
    start_time = time.time()
    doc_id = state["document_id"]
    ocr_conf = float(state.get("ocr_confidence", 0.85))
    meta_conf = float(state.get("metadata_confidence", 0.85))
    vision_metrics = state.get("vision_metrics", {})
    vision_quality = float(vision_metrics.get("quality_score", 0.85))
    policy_status = state.get("policy_status", "NEW_POLICY")

    logs = list(state.get("logs", []))
    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent_name": "GovernanceAgent",
        "status": "IN_PROGRESS",
        "message": "Assessing multi-agent pipeline confidence, policy risks, and HITL governance criteria"
    })

    # Calculate weighted composite confidence score
    composite_confidence = round(
        (ocr_conf * 0.40) + (meta_conf * 0.35) + (vision_quality * 0.25),
        2
    )

    review_reasons: List[str] = []
    requires_human_review = False

    # Check 1: Confidence threshold safeguard
    if composite_confidence < settings.CONFIDENCE_THRESHOLD:
        requires_human_review = True
        review_reasons.append(
            f"Overall pipeline confidence ({int(composite_confidence * 100)}%) is below mandatory threshold ({int(settings.CONFIDENCE_THRESHOLD * 100)}%)."
        )

    # Check 2: Potential Policy Conflict detected
    if policy_status == "POTENTIAL_CONFLICT":
        requires_human_review = True
        review_reasons.append(
            "Potential Policy Conflict detected against historical baseline orders. Officer verification required."
        )

    # Check 3: Skewed scanning or low image quality
    if vision_metrics.get("is_skewed") and abs(vision_metrics.get("skew_angle", 0)) > 5.0:
        requires_human_review = True
        review_reasons.append(
            f"Document image exhibits high optical skew ({vision_metrics.get('skew_angle')}°)."
        )

    # Check 4: Incomplete crucial administrative metadata
    if state.get("reference_number") in ["N/A", "Unknown", None, ""]:
        requires_human_review = True
        review_reasons.append("Official reference/dispatch number could not be conclusively identified.")

    approval_status = "PENDING" if requires_human_review else "APPROVED"

    # Persist state to SQLite Database
    try:
        db = SessionLocal()
        existing = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        if not existing:
            existing = DocumentRecord(id=doc_id)
            db.add(existing)

        existing.file_name = state.get("file_name", "document.pdf")
        existing.file_path = state.get("file_path", "")
        existing.file_type = state.get("file_type", "pdf")
        existing.document_type = state.get("document_type", "Circular")
        existing.issuing_authority = state.get("issuing_authority", "Unknown")
        existing.reference_number = state.get("reference_number", "N/A")
        existing.date_of_issue = state.get("date_of_issue")
        existing.effective_date = state.get("effective_date")
        existing.subject = state.get("subject", "")
        existing.raw_text = state.get("raw_text", "")
        existing.cleaned_text = state.get("cleaned_text", "")
        existing.summary_hindi = state.get("summary_hindi", "")
        existing.summary_english = state.get("summary_english", "")
        existing.policy_status = policy_status
        existing.policy_conflict_details = state.get("policy_conflict_details")
        existing.overall_confidence = composite_confidence
        existing.requires_human_review = requires_human_review
        existing.approval_status = approval_status
        existing.extracted_entities = state.get("extracted_entities", {})
        existing.actionable_tasks = state.get("actionable_tasks", [])
        existing.vision_metrics = vision_metrics
        existing.logs = logs

        db.commit()
        db.close()
    except Exception as db_err:
        print(f"Error persisting document record to database: {db_err}")

    # Index into ChromaDB vector store for ongoing RAG knowledge base
    try:
        vector_store_instance.add_document(
            doc_id=doc_id,
            text=state.get("cleaned_text", ""),
            metadata={
                "document_type": state.get("document_type", "Circular"),
                "reference_number": state.get("reference_number", "N/A"),
                "issuing_authority": state.get("issuing_authority", "Unknown"),
                "date_of_issue": state.get("date_of_issue", "N/A"),
                "subject": state.get("subject", "")
            }
        )
    except Exception as vec_err:
        print(f"Error adding document to vector store: {vec_err}")

    elapsed = round(time.time() - start_time, 2)
    status_msg = (
        f"HITL Review Required: Reasons: {', '.join(review_reasons)}"
        if requires_human_review
        else f"Automated Governance Passed (Confidence: {int(composite_confidence * 100)}%)"
    )

    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent_name": "GovernanceAgent",
        "status": "COMPLETED",
        "message": f"Governance assessment completed in {elapsed}s | {status_msg}",
        "data": {
            "composite_confidence": composite_confidence,
            "requires_human_review": requires_human_review,
            "approval_status": approval_status,
            "review_reasons": review_reasons
        }
    })

    return {
        "overall_confidence": composite_confidence,
        "requires_human_review": requires_human_review,
        "review_reasons": review_reasons,
        "approval_status": approval_status,
        "logs": logs,
        "current_step": "pipeline_complete"
    }
