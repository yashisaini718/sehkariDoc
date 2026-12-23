import time
import re
from datetime import datetime
from typing import Dict, Any
from app.agents.state import AgentState
from app.utils.prompt_templates import METADATA_EXTRACTION_SYSTEM
from app.utils.llm_client import call_llm_json

def extract_metadata_heuristics(text: str) -> Dict[str, Any]:
    """
    Deterministic rule-based extractor for official Hindi circular patterns.
    Used as high-reliability baseline and fallback.
    """
    metadata = {
        "document_type": "परिपत्र / Circular",
        "issuing_authority": "शासन / Government Department",
        "reference_number": "N/A",
        "date_of_issue": None,
        "effective_date": None,
        "subject": "",
        "extracted_entities": {
            "ministries_departments": [],
            "officer_designations": [],
            "locations_jurisdictions": [],
            "referenced_acts_rules": []
        },
        "metadata_confidence": 0.85
    }

    if not text:
        return metadata

    # 1. Document type detection
    if "शासनादेश" in text:
        metadata["document_type"] = "शासनादेश / Government Order (GO)"
    elif "कार्यालय ज्ञाप" in text or "ज्ञाप" in text:
        metadata["document_type"] = "कार्यालय ज्ञाप / Office Memorandum"
    elif "कार्यालय आदेश" in text:
        metadata["document_type"] = "कार्यालय आदेश / Office Order"
    elif "अधिसूचना" in text:
        metadata["document_type"] = "अधिसूचना / Gazette Notification"
    elif "परिपत्र" in text:
        metadata["document_type"] = "परिपत्र / Circular"

    # 2. Reference / Dispatch number
    ref_match = re.search(r'(?:पत्रांक|संख्या|क्रमांक|Ref\s*No\.?|Letter\s*No\.?|Order\s*No\.?)\s*[:\-]?\s*([^\n\r,]+)', text, flags=re.IGNORECASE)
    if ref_match:
        val = ref_match.group(1).strip()
        # Clean up any trailing labels
        val = re.split(r'(?:दिनांक|Dated|दिनांकित)', val)[0].strip()
        if len(val) >= 2:
            metadata["reference_number"] = val

    # 3. Date of issue
    date_match = re.search(r'(?:दिनांक|Dated|दिनांकित)\s*[:\-]?\s*([0-9\u0966-\u096F]{1,2}\s+[^\n,]+?[0-9\u0966-\u096F]{4}|[0-9\u0966-\u096F]{1,2}[\/\.\-][0-9\u0966-\u096F]{1,2}[\/\.\-][0-9\u0966-\u096F]{2,4})', text)
    if date_match:
        metadata["date_of_issue"] = date_match.group(1).strip()

    # 4. Subject
    sub_match = re.search(r'(?:विषय|Sub(?:ject)?)\s*[:\-]\s*(.*?)(?=\n\n|महोदय|Sir|आदेश|\Z)', text, flags=re.DOTALL | re.IGNORECASE)
    if sub_match:
        metadata["subject"] = sub_match.group(1).replace('\n', ' ').strip()
    else:
        lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 10 and not any(k in line for k in ["पत्रांक", "दिनांक", "शासन"])]
        metadata["subject"] = lines[0] if lines else "शासकीय परिपत्र"

    # 5. Issuing Authority
    auth_match = re.search(r'([^\n]+(?:शासन|मंत्रालय|विभाग|निदेशालय|आयोग|कार्यालय|Directorate|Ministry|Department|अनुभाग)[^\n]*)', text)
    if auth_match:
        metadata["issuing_authority"] = auth_match.group(1).strip()

    return metadata

def metadata_agent(state: AgentState) -> Dict[str, Any]:
    """
    Agent 3: Classification & Structured Metadata Agent
    - Classifies document type
    - Extracts structured fields: issuing_authority, reference_number, date_of_issue, subject, NER
    """
    start_time = time.time()
    cleaned_text = state.get("cleaned_text", "")
    
    logs = list(state.get("logs", []))
    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent_name": "MetadataAgent",
        "status": "IN_PROGRESS",
        "message": "Classifying document type and extracting structured administrative entities"
    })

    # Prepare default fallback
    heuristic_meta = extract_metadata_heuristics(cleaned_text)
    
    user_prompt = f"Analyze and extract structured metadata from this official Hindi/bilingual document:\n\n{cleaned_text[:4000]}"
    
    extracted = call_llm_json(
        system_prompt=METADATA_EXTRACTION_SYSTEM,
        user_content=user_prompt,
        default_fallback=heuristic_meta
    )

    # Ensure key fields are populated with high-reliability fallback priority
    doc_type = extracted.get("document_type") or heuristic_meta["document_type"]
    issuing_auth = extracted.get("issuing_authority") or heuristic_meta["issuing_authority"]
    ref_num = extracted.get("reference_number")
    if not ref_num or ref_num == "N/A":
        ref_num = heuristic_meta["reference_number"]

    date_issue = extracted.get("date_of_issue") or heuristic_meta.get("date_of_issue")
    eff_date = extracted.get("effective_date") or heuristic_meta.get("effective_date")
    subject = extracted.get("subject") or heuristic_meta["subject"]
    entities = extracted.get("extracted_entities") or heuristic_meta["extracted_entities"]
    meta_conf = float(extracted.get("metadata_confidence", 0.90))

    elapsed = round(time.time() - start_time, 2)
    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent_name": "MetadataAgent",
        "status": "COMPLETED",
        "message": f"Classified as '{doc_type}' | Ref: {ref_num} | Authority: {issuing_auth} in {elapsed}s",
        "data": {
            "document_type": doc_type,
            "reference_number": ref_num,
            "issuing_authority": issuing_auth,
            "confidence": meta_conf
        }
    })

    return {
        "document_type": doc_type,
        "issuing_authority": issuing_auth,
        "reference_number": ref_num,
        "date_of_issue": date_issue,
        "effective_date": eff_date,
        "subject": subject,
        "extracted_entities": entities,
        "metadata_confidence": meta_conf,
        "logs": logs,
        "current_step": "metadata_agent_complete"
    }
