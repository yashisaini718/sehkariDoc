from typing import Dict, Any
import uuid
from langgraph.graph import StateGraph, END
from app.agents.state import AgentState
from app.agents.vision_agent import vision_agent
from app.agents.ocr_agent import ocr_agent
from app.agents.metadata_agent import metadata_agent
from app.agents.policy_rag_agent import policy_rag_agent
from app.agents.action_agent import action_agent
from app.agents.governance_agent import governance_agent

def create_workflow_graph():
    """
    Constructs the LangGraph Multi-Agent Orchestration workflow.
    
    Nodes:
    1. vision_agent: Visual QC, deskewing & adaptive OpenCV filtering
    2. ocr_agent: Bilingual Tesseract / PyMuPDF OCR & Devanagari text repair
    3. metadata_agent: Document classification & structured entity extraction
    4. policy_rag_agent: ChromaDB vector search & policy conflict detector
    5. action_agent: Bilingual summary & actionable task synthesizer
    6. governance_agent: Composite confidence router & HITL safeguard
    """
    workflow = StateGraph(AgentState)

    # Add agent nodes
    workflow.add_node("vision_agent", vision_agent)
    workflow.add_node("ocr_agent", ocr_agent)
    workflow.add_node("metadata_agent", metadata_agent)
    workflow.add_node("policy_rag_agent", policy_rag_agent)
    workflow.add_node("action_agent", action_agent)
    workflow.add_node("governance_agent", governance_agent)

    # Set entry point
    workflow.set_entry_point("vision_agent")

    # Connect sequential multi-agent edges
    workflow.add_edge("vision_agent", "ocr_agent")
    workflow.add_edge("ocr_agent", "metadata_agent")
    workflow.add_edge("metadata_agent", "policy_rag_agent")
    workflow.add_edge("policy_rag_agent", "action_agent")
    workflow.add_edge("action_agent", "governance_agent")
    workflow.add_edge("governance_agent", END)

    return workflow.compile()

# Pre-compiled multi-agent graph
app_graph = create_workflow_graph()

def run_document_pipeline(
    file_path: str,
    file_name: str,
    file_type: str = "application/pdf",
    document_id: str = None
) -> Dict[str, Any]:
    """
    Convenience function to execute the complete multi-agent pipeline
    over a target Hindi/bilingual government document.
    """
    if not document_id:
        document_id = str(uuid.uuid4())[:8]

    initial_state: AgentState = {
        "document_id": document_id,
        "file_path": file_path,
        "file_name": file_name,
        "file_type": file_type,
        "vision_metrics": {},
        "cleaned_image_paths": [],
        "raw_text": "",
        "cleaned_text": "",
        "ocr_confidence": 0.0,
        "ocr_language": "hin+eng",
        "ocr_metadata": {},
        "document_type": "परिपत्र / Circular",
        "issuing_authority": "Unknown",
        "reference_number": "N/A",
        "date_of_issue": None,
        "effective_date": None,
        "subject": "",
        "extracted_entities": {},
        "metadata_confidence": 0.0,
        "policy_status": "NEW_POLICY",
        "policy_conflict_details": None,
        "cited_references": [],
        "similar_circulars": [],
        "summary_hindi": "",
        "summary_english": "",
        "actionable_tasks": [],
        "key_points": [],
        "overall_confidence": 0.0,
        "requires_human_review": False,
        "review_reasons": [],
        "approval_status": "PENDING",
        "officer_comments": None,
        "logs": [],
        "current_step": "initialized",
        "error": None
    }

    final_state = app_graph.invoke(initial_state)
    return final_state
