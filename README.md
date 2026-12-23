# 🏛️ Multi-Agent Hindi Government Document Processing & Policy Analytics System (राज-दस्तावेज़ AI)

A production-ready, full-stack multi-agent AI system built in Python for ingesting, cleaning, parsing, analyzing, cross-referencing, and summarizing official Hindi and bilingual (Hindi-English) government documents (circulars, office orders, notifications, and gazettes).

---

## 📌 Architecture Overview

The system utilizes **LangGraph** to coordinate six specialized AI agents communicating via a unified typed state, coupled with **FastAPI** on the backend, **ChromaDB** for vector cross-referencing, and **SQLAlchemy / SQLite** for persistence.

```mermaid
graph TD
    A[📄 Uploaded Hindi Circular / PDF] --> B[👁️ Agent 1: Vision & Quality Agent]
    B -->|Deskewed & Binarized Image| C[🔤 Agent 2: Bilingual OCR & Devanagari Repair]
    C -->|Cleaned Devanagari Text| D[🏷️ Agent 3: Classification & Metadata NER]
    D -->|Structured Schema| E[⚖️ Agent 4: Policy RAG & Conflict Detector]
    E -->|ChromaDB Precedents Checked| F[⚡ Agent 5: Actionable Tasks & Summary Agent]
    F -->|Bilingual Directives & Tasks| G[🛡️ Agent 6: HITL Safeguard & Confidence Router]
    G -->|Confidence < 80% or Conflict| H[✍️ HITL Approval Queue API]
    G -->|Confidence >= 80% & Clear| I[✅ SQLite DB & ChromaDB Vector Store]
```

---

## 🤖 The Six Specialized Agents

| # | Agent Name | File | Primary Responsibility |
|---|------------|------|------------------------|
| **1** | **Vision Inspection Agent** | `app/agents/vision_agent.py` | DPI/contrast/skewness evaluation via OpenCV, adaptive binarization, morphological opening, and auto-deskewing. |
| **2** | **Bilingual OCR Agent** | `app/agents/ocr_agent.py` | Tesseract OCR (`hin+eng`) / PyMuPDF digital extraction, fixing broken Devanagari ligatures (*matras*, *halants*, *samyuktakshars*). |
| **3** | **Metadata & NER Agent** | `app/agents/metadata_agent.py` | Classifies document type (*शासनादेश, परिपत्र, कार्यालय ज्ञाप, अधिसूचना*) and extracts structured fields (`reference_number`, `issuing_authority`, `date_of_issue`, `subject`). |
| **4** | **Policy Cross-Ref Agent** | `app/agents/policy_rag_agent.py` | Queries ChromaDB vector store against historical government circulars to detect `NEW_POLICY`, `AMENDMENT`, or `POTENTIAL_CONFLICT`. |
| **5** | **Action Intelligence Agent**| `app/agents/action_agent.py` | Generates pure formal Hindi and English executive summaries and extracts structured action items (`assignee`, `task_description`, `deadline`, `priority`). |
| **6** | **HITL Governance Agent** | `app/agents/governance_agent.py` | Calculates composite confidence score. If confidence < 80% or conflict detected, sets `requires_human_review = True` and routes to officer approval. |

---

## 📁 Project Directory Structure

```text
hindi_doc_agentic_system/
├── README.md
├── requirements.txt
├── .env.example
├── .env
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI server & REST API
│   ├── config.py                   # Pydantic environment configuration
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── state.py                # LangGraph unified state & Pydantic models
│   │   ├── vision_agent.py         # Agent 1: OpenCV image inspection & filtering
│   │   ├── ocr_agent.py            # Agent 2: Bilingual Tesseract OCR & Devanagari repair
│   │   ├── metadata_agent.py       # Agent 3: Classifier & Structured NER extractor
│   │   ├── policy_rag_agent.py     # Agent 4: Policy RAG & conflict cross-referencer
│   │   ├── action_agent.py         # Agent 5: Bilingual summary & task extractor
│   │   └── governance_agent.py     # Agent 6: HITL safeguard & confidence router
│   ├── graph/
│   │   ├── __init__.py
│   │   └── workflow.py             # LangGraph state machine & edge compilation
│   ├── db/
│   │   ├── __init__.py
│   │   ├── database.py             # SQLAlchemy models & SQLite setup
│   │   └── vector_store.py         # ChromaDB client & baseline policy seeding
│   └── utils/
│       ├── __init__.py
│       ├── ocr_utils.py            # OpenCV deskewing, binarization, Devanagari cleaner
│       ├── prompt_templates.py     # Prompts for Devanagari analysis
│       └── llm_client.py           # Multi-provider LLM helper (Gemini / OpenAI / Fallback)
└── tests/
    └── test_pipeline.py            # Comprehensive unit and integration test suite
```

---

## 🚀 Quickstart & Installation

### 1. Prerequisites
- Python 3.11 or 3.12+
- Tesseract OCR (with Hindi training data):
  - macOS: `brew install tesseract tesseract-lang`
  - Ubuntu/Debian: `sudo apt-get install tesseract-ocr tesseract-ocr-hin`

### 2. Environment Setup
```bash
# Clone or navigate to the repository
cd /path/to/Document_Analyzer

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure `.env`
Copy the example environment file and set your preferred LLM provider:
```bash
cp .env.example .env
```
Edit `.env`:
```env
LLM_PROVIDER="gemini" # or "openai"
GEMINI_API_KEY="your-gemini-key"
# or OPENAI_API_KEY="your-openai-key"
```

---

## 🏃 Running the Backend

### Launch FastAPI Backend Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- API Docs: `http://localhost:8000/docs`

---

## 🧪 Running the Test Suite

Execute the test suite covering OCR processing, heuristics, ChromaDB vector queries, LangGraph execution, and FastAPI endpoints:
```bash
pytest tests/test_pipeline.py -v
```

---

## 🌐 API Endpoints Summary

- `POST /api/v1/documents/upload` : Upload circular and run the complete LangGraph multi-agent pipeline.
- `GET /api/v1/documents` : List all ingested government documents.
- `GET /api/v1/documents/{doc_id}` : Retrieve detailed agent trace, summary, extracted tasks, and vision metrics.
- `POST /api/v1/documents/{doc_id}/approve` : Submit officer HITL review decision (`APPROVED`, `REJECTED`, `MODIFIED`).
- `POST /api/v1/documents/{doc_id}/qa` : Multi-turn conversational RAG Q&A grounded in document context.
