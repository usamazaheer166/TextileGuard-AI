from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

T = TypeVar("T")


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    full_name: str = Field(min_length=1, max_length=120)

    @field_validator("full_name")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("Name must not be empty.")
        return v


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=72)


class UserOut(ORM):
    id: uuid.UUID
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime
    last_login_at: datetime | None = None


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


class ProfileUpdate(BaseModel):
    full_name: str = Field(min_length=1, max_length=120)


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=72)
    new_password: str = Field(min_length=8, max_length=72)


class AdminUserCreate(RegisterIn):
    role: Literal["admin", "user"] = "user"


class AdminUserUpdate(BaseModel):
    role: Literal["admin", "user"] | None = None
    is_active: bool | None = None
    full_name: str | None = Field(default=None, min_length=1, max_length=120)


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    id: int | None = None
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox


class DecisionOut(BaseModel):
    recommendation: Literal["pass", "review", "reject"]
    effective_decision: Literal["pass", "review", "reject"]
    severity_score: float
    reasons: list[str]
    override: Literal["pass", "review", "reject"] | None = None
    override_reason: str | None = None
    overridden_at: datetime | None = None
    disclaimer: str = (
        "Project-defined configurable decision support — not a universal textile-industry certification."
    )


class ModelRef(BaseModel):
    id: uuid.UUID
    name: str
    version: str
    sha256: str


class OwnerRef(ORM):
    id: uuid.UUID
    email: str
    full_name: str


class InspectionOut(BaseModel):
    id: uuid.UUID
    batch_job_id: uuid.UUID | None = None
    status: Literal["completed", "failed"]
    outcome: Literal["defects_detected", "no_defects_detected", "failed"]
    original_filename: str
    created_at: datetime
    confidence_threshold: float
    iou_threshold: float
    image_width: int | None
    image_height: int | None
    detection_count: int
    inference_ms: float | None
    is_saved: bool
    notes: str | None
    error_message: str | None
    detections: list[DetectionOut]
    class_counts: dict[str, int]
    decision: DecisionOut
    model: ModelRef | None
    owner: OwnerRef | None = None
    image_urls: dict[str, str]


class InspectionPatch(BaseModel):
    is_saved: bool | None = None
    notes: str | None = Field(default=None, max_length=1000)
    decision_override: Literal["pass", "review", "reject"] | None = None
    decision_override_reason: str | None = Field(default=None, max_length=500)
    clear_override: bool = False


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int


class BatchJobOut(BaseModel):
    id: uuid.UUID
    name: str
    status: str
    total_files: int
    succeeded_files: int
    failed_files: int
    total_defects: int
    decision_counts: dict[str, int]
    failures: list[dict[str, Any]]
    created_at: datetime
    completed_at: datetime | None = None
    items: list[InspectionOut] = []


class DecisionSettingsIn(BaseModel):
    reject_high_conf: float = Field(0.45, ge=0.1, le=0.95)
    reject_total_defects: int = Field(3, ge=1, le=20)
    reject_needle_mark_count: int = Field(5, ge=1, le=50)
    reject_severity_score: float = Field(3.0, ge=0.5, le=20.0)
    uncertainty_margin: float = Field(0.12, ge=0.02, le=0.4)


class AgentChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: uuid.UUID | None = None
    inspection_id: uuid.UUID | None = None
    batch_id: uuid.UUID | None = None


class AgentMessageOut(BaseModel):
    id: int
    role: str
    content: str
    tool_calls: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    provider_info: dict[str, Any] | None = None
    inspection_id: uuid.UUID | None = None
    created_at: datetime


class AgentConversationOut(BaseModel):
    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[AgentMessageOut] = []


class KnowledgeDocOut(BaseModel):
    id: uuid.UUID
    filename: str
    title: str
    content_type: str
    size_bytes: int
    chunk_count: int
    redactions_count: int
    created_at: datetime
