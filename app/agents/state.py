from typing import TypedDict, List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ActionTask(BaseModel):
    assignee: str = Field(description="Designated officer, department, or committee responsible")
    task_description: str = Field(description="Precise actionable directive in clear terms")
    deadline: Optional[str] = Field(default=None, description="Explicit deadline or date specified")
    priority: str = Field(default="Medium", description="High, Medium, Low priority level")

class DocumentMetadata(BaseModel):
    document_type: str = Field(description="Circular, Office Order, Notification, Gazette, etc.")
    issuing_authority: Optional[str] = Field(default="Unknown Authority", description="Ministry/Department/Office issuing the order")
    reference_number: Optional[str] = Field(default="N/A", description="Official reference / dispatch / file number")
    date_of_issue: Optional[str] = Field(default=None, description="Date when circular was released")
    effective_date: Optional[str] = Field(default=None, description="Date from which directive comes into effect")
    subject: Optional[str] = Field(default="", description="Subject or subject line in Hindi / English")
    extracted_entities: Dict[str, Any] = Field(default_factory=dict, description="Named entities such as departments, locations, laws cited")

class AgentLogEntry(BaseModel):
    timestamp: str
    agent_name: str
    status: str
    message: str
    data: Optional[Dict[str, Any]] = None

class AgentState(TypedDict):
    # Document Identifiers & Inputs
    document_id: str
    file_path: str
    file_name: str
    file_type: str  # 'pdf', 'image/png', 'image/jpeg', etc.

    # Agent 1: Vision Inspection & OpenCV Filtering
    vision_metrics: Dict[str, Any]
    cleaned_image_paths: List[str]

    # Agent 2: Bilingual OCR & Text Cleaner
    raw_text: str
    cleaned_text: str
    ocr_confidence: float
    ocr_language: str
    ocr_metadata: Dict[str, Any]

    # Agent 3: Classification & Structured Metadata
    document_type: str
    issuing_authority: str
    reference_number: str
    date_of_issue: Optional[str]
    effective_date: Optional[str]
    subject: str
    extracted_entities: Dict[str, Any]
    metadata_confidence: float

    # Agent 4: Policy Cross-Referencing & Conflict Detector
    policy_status: str  # 'NEW_POLICY', 'AMENDMENT', 'POTENTIAL_CONFLICT', 'NO_CONFLICT'
    policy_conflict_details: Optional[str]
    cited_references: List[str]
    similar_circulars: List[Dict[str, Any]]

    # Agent 5: Actionable Intelligence & Synthesis
    summary_hindi: str
    summary_english: str
    actionable_tasks: List[Dict[str, Any]]
    key_points: List[str]

    # Agent 6: HITL Safeguard & Confidence Routing
    overall_confidence: float
    requires_human_review: bool
    review_reasons: List[str]
    approval_status: str  # 'PENDING', 'APPROVED', 'REJECTED', 'MODIFIED'
    officer_comments: Optional[str]

    # Multi-Agent Trace & Logging
    logs: List[Dict[str, Any]]
    current_step: str
    error: Optional[str]
