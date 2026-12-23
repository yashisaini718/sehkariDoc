import os
import pytest
import numpy as np
import cv2
from pathlib import Path
from fastapi.testclient import TestClient

from app.utils.ocr_utils import (
    calculate_image_quality_metrics,
    estimate_skew_angle,
    deskew_image,
    clean_hindi_devanagari_text
)
from app.agents.metadata_agent import extract_metadata_heuristics
from app.db.vector_store import vector_store_instance
from app.graph.workflow import run_document_pipeline
from app.main import app

client = TestClient(app)

def test_ocr_utils_text_cleaning():
    raw_sample = "पत्रा क : 102/2026/वित्त | दिना क : 15 जनवरी 2026\nवि ष य : GeM पोर्टल के उपयोग के संबंध में ।"
    cleaned = clean_hindi_devanagari_text(raw_sample)
    
    assert "पत्रांक:" in cleaned
    assert "दिनांक:" in cleaned
    assert "विषय:" in cleaned
    assert "।" in cleaned

def test_image_quality_metrics():
    # Create synthetic test image
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.putText(img, "Government of India", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    metrics = calculate_image_quality_metrics(img)
    assert "quality_score" in metrics
    assert "skew_angle" in metrics
    assert "sharpness_var" in metrics
    assert metrics["dimensions"]["width"] == 600

def test_metadata_extraction_heuristics():
    hindi_doc = """
    उत्तर प्रदेश शासन, वित्त विभाग
    पत्रांक: 55/2026/वित्त-नियम-4
    दिनांक: 20 फरवरी 2026
    
    शासनादेश
    
    विषय: समस्त विभागों में ई-प्रोक्योरमेंट के माध्यम से निविदा आमंत्रण की अनिवार्यता।
    
    महोदय,
    उपर्युक्त विषय पर मुझे यह कहने का निर्देश हुआ है कि सभी सरकारी क्रय अनिवार्य रूप से ई-पोर्टल पर होंगे।
    """
    meta = extract_metadata_heuristics(hindi_doc)
    assert meta["document_type"] == "शासनादेश / Government Order (GO)"
    assert "55/2026" in meta["reference_number"]
    assert "20 फरवरी 2026" in meta["date_of_issue"]
    assert "ई-प्रोक्योरमेंट" in meta["subject"]

def test_policy_vector_store():
    # Verify baseline seeding and querying
    results = vector_store_instance.query_similar_policies("GeM पोर्टल सरकारी खरीद सामग्री", n_results=2)
    assert len(results) > 0
    assert "metadata" in results[0]

def test_end_to_end_langgraph_pipeline(tmp_path):
    # Create sample image document for test
    test_img_path = tmp_path / "sample_circular.png"
    img = np.ones((500, 700, 3), dtype=np.uint8) * 255
    cv2.putText(img, "UTTAR PRADESH SHASAN", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "Circular No: 99/2026/ADM", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "Subject: Digital Signature Mandatory", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.imwrite(str(test_img_path), img)

    result = run_document_pipeline(
        file_path=str(test_img_path),
        file_name="sample_circular.png",
        file_type="image/png",
        document_id="test_doc_01"
    )

    assert result["document_id"] == "test_doc_01"
    assert result["current_step"] == "pipeline_complete"
    assert "summary_hindi" in result
    assert "summary_english" in result
    assert "actionable_tasks" in result
    assert "overall_confidence" in result
    assert len(result["logs"]) >= 6

def test_fastapi_endpoints(tmp_path):
    # 1. Health check
    res_root = client.get("/")
    assert res_root.status_code == 200

    # 2. Upload document
    test_img_path = tmp_path / "api_test.png"
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.imwrite(str(test_img_path), img)

    with open(test_img_path, "rb") as f:
        res_upload = client.post(
            "/api/v1/documents/upload",
            files={"file": ("api_test.png", f, "image/png")}
        )
    assert res_upload.status_code == 200
    doc_id = res_upload.json()["document_id"]

    # 3. Get document
    res_get = client.get(f"/api/v1/documents/{doc_id}")
    assert res_get.status_code == 200
    assert res_get.json()["id"] == doc_id

    # 4. HITL Approval
    res_appr = client.post(
        f"/api/v1/documents/{doc_id}/approve",
        json={"approval_status": "APPROVED", "officer_comments": "Verified and sanctioned"}
    )
    assert res_appr.status_code == 200
    assert res_appr.json()["approval_status"] == "APPROVED"

    # 5. Q&A
    res_qa = client.post(
        f"/api/v1/documents/{doc_id}/qa",
        json={"question": "इस आदेश का मुख्य विषय क्या है?"}
    )
    assert res_qa.status_code == 200
    assert "answer" in res_qa.json()
