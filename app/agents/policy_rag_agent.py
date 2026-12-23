import time
import re
from datetime import datetime
from typing import Dict, Any, List
from app.agents.state import AgentState
from app.db.vector_store import vector_store_instance
from app.utils.prompt_templates import POLICY_CROSS_REFERENCE_SYSTEM
from app.utils.llm_client import call_llm_json

def policy_rag_agent(state: AgentState) -> Dict[str, Any]:
    """
    Agent 4: Policy Cross-Referencing & Conflict Detector
    - Queries ChromaDB for historically related policies / circulars
    - Analyzes potential legal/administrative conflicts, amendments, or fresh policies
    """
    start_time = time.time()
    cleaned_text = state.get("cleaned_text", "")
    subject = state.get("subject", "")
    reference_number = state.get("reference_number", "N/A")
    
    logs = list(state.get("logs", []))
    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent_name": "PolicyRAGAgent",
        "status": "IN_PROGRESS",
        "message": f"Querying ChromaDB vector store for past policy precedents & conflict cross-referencing"
    })

    # Query vector store with subject + first 500 chars of text
    query = f"{subject} {cleaned_text[:500]}".strip()
    similar_policies = vector_store_instance.query_similar_policies(query_text=query, n_results=3)

    # Format context of past circulars for comparison
    past_policies_context = ""
    if similar_policies:
        for idx, p in enumerate(similar_policies, start=1):
            meta = p.get("metadata", {})
            past_policies_context += (
                f"\n[Past Circular #{idx}]\n"
                f"- Reference No: {meta.get('reference_number', 'Unknown')}\n"
                f"- Issuing Dept: {meta.get('issuing_authority', 'Unknown')}\n"
                f"- Date: {meta.get('date_of_issue', 'Unknown')}\n"
                f"- Text Snippet: {p.get('text', '')}\n"
            )
    else:
        past_policies_context = "No closely related historical circulars found in vector database."

    # Heuristic fallback if LLM is unavailable
    cited_numbers = re.findall(r'(?:संख्या|पत्रांक|शासनादेश संख्या|order no\.?)\s*[:\-]?\s*([0-9A-Za-z\u0900-\u097F\-\/\.]+)', cleaned_text)
    cited_numbers = list(set(cited_numbers))

    # Basic heuristic check for conflict keywords
    is_amendment = any(kw in cleaned_text for kw in ["संशोधन", "आंशिक संशोधन", "अतिक्रमण", "संशोधित", "amendment", "supersedes", "in modification of"])
    has_conflict_risk = "रद्द किया जाता है" in cleaned_text or "विपरीत" in cleaned_text or "शून्य" in cleaned_text

    if is_amendment:
        default_status = "AMENDMENT"
        default_details = "यह परिपत्र पूर्व में जारी आदेशों के आंशिक संशोधन अथवा विस्तार के रूप में निर्गत किया गया है।"
    elif has_conflict_risk:
        default_status = "POTENTIAL_CONFLICT"
        default_details = "दस्तावेज़ में पूर्व आदेशों के निरस्तीकरण अथवा परिवर्तन का उल्लेख है, जो पूर्व नीति से भिन्नता दर्शा सकता है।"
    else:
        default_status = "NEW_POLICY"
        default_details = "दस्तावेज़ में प्रस्तुत निर्देश एक नई प्रशासनिक नीति अथवा मानक संचालन प्रक्रिया (SOP) के रूप में प्रतीत होते हैं।"

    default_fallback = {
        "policy_status": default_status,
        "policy_conflict_details": default_details,
        "cited_references": cited_numbers,
        "conflict_severity": "MEDIUM" if default_status == "POTENTIAL_CONFLICT" else "NONE",
        "policy_impact_score": 0.80
    }

    user_prompt = f"""Analyze the newly submitted document against historical baseline circulars:

NEW DOCUMENT TEXT:
{cleaned_text[:3500]}

HISTORICAL POLICIES RETRIEVED FROM DATABASE:
{past_policies_context}

Determine if this new document introduces a NEW_POLICY, AMENDMENT, POTENTIAL_CONFLICT, or NO_CONFLICT. Detail your legal and administrative rationale."""

    result = call_llm_json(
        system_prompt=POLICY_CROSS_REFERENCE_SYSTEM,
        user_content=user_prompt,
        default_fallback=default_fallback
    )

    policy_status = result.get("policy_status") or default_fallback["policy_status"]
    conflict_details = result.get("policy_conflict_details") or default_fallback["policy_conflict_details"]
    cited_refs = result.get("cited_references") or default_fallback["cited_references"]

    elapsed = round(time.time() - start_time, 2)
    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent_name": "PolicyRAGAgent",
        "status": "COMPLETED",
        "message": f"Policy RAG evaluation completed: Status={policy_status} | Cited References: {len(cited_refs)} in {elapsed}s",
        "data": {
            "status": policy_status,
            "matched_policies_count": len(similar_policies),
            "cited_references": cited_refs
        }
    })

    return {
        "policy_status": policy_status,
        "policy_conflict_details": conflict_details,
        "cited_references": cited_refs,
        "similar_circulars": similar_policies,
        "logs": logs,
        "current_step": "policy_rag_agent_complete"
    }
