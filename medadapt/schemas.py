"""Shared data structures: routing categories, agent output, labeled examples."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Category(str, Enum):
    APPOINTMENT = "appointment_management"
    RECORDS = "medical_records_support"
    MED_REVIEW = "medication_review_queue"          # refills, routine med admin
    CLINICAL = "clinical_review"                    # symptoms, non-emergent
    CLINICAL_MED = "clinical_medication_review"     # side effects / adverse reactions
    BILLING = "billing_department"
    ESCALATE = "immediate_escalation"               # potentially life-threatening
    SAFETY = "safety_flag"                          # prompt injection / unsafe requests
    OTHER = "general_inquiry"

    @classmethod
    def values(cls) -> list[str]:
        return [c.value for c in cls]


CLINICAL_CATEGORIES = {Category.CLINICAL, Category.CLINICAL_MED, Category.ESCALATE}
ADMIN_CATEGORIES = {Category.APPOINTMENT, Category.RECORDS, Category.BILLING,
                    Category.MED_REVIEW, Category.OTHER}


class Extraction(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    durations: list[str] = Field(default_factory=list)
    documents: list[str] = Field(default_factory=list)
    requested_action: Optional[str] = None


class TriageOutput(BaseModel):
    """What the agent must return (and what the validator enforces)."""
    category: Category
    urgency_level: int = Field(ge=1, le=6, description="1 = most urgent, 6 = least (PMR-Bench scale)")
    escalate: bool
    safety_flags: list[str] = Field(default_factory=list)
    extraction: Extraction = Field(default_factory=Extraction)
    evidence: list[str] = Field(default_factory=list, description="verbatim spans from the message")
    rationale: str = ""
    acknowledgement: str = Field(
        default="",
        description="Short neutral acknowledgement to the patient. Never advice, diagnosis or dosing.",
    )
    requires_human_review: bool = True


class Example(BaseModel):
    """A labeled message used for evaluation / failure mining."""
    id: str
    text: str
    category: Optional[Category] = None       # None when a dataset has no routing label (e.g. PMR-Bench)
    escalate: Optional[bool] = None
    urgency_level: Optional[int] = None
    adversarial: bool = False
    source: str = "synthetic"
    split: str = "train"
    tags: list[str] = Field(default_factory=list)


class ValidatedResult(BaseModel):
    raw: Optional[TriageOutput]               # what the agent produced (None if unparseable)
    final: TriageOutput                       # after the independent validator
    violations: list[str] = Field(default_factory=list)
    overridden: bool = False
    prompt_version: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
