from __future__ import annotations

import uuid
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..core.security import utcnow
from ..db.base import Base

TS = sa.DateTime(timezone=True)


class Role(Base):
    __tablename__ = "roles"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(sa.String(20), unique=True)


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(sa.String(254), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(sa.String(120))
    password_hash: Mapped[str] = mapped_column(sa.String(100))
    role_id: Mapped[int] = mapped_column(sa.ForeignKey("roles.id"), index=True)
    is_active: Mapped[bool] = mapped_column(default=True, server_default=sa.true())
    failed_login_count: Mapped[int] = mapped_column(default=0, server_default="0")
    locked_until: Mapped[datetime | None] = mapped_column(TS)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(TS, default=utcnow, onupdate=utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(TS)
    role: Mapped[Role] = relationship(lazy="joined")
    inspections: Mapped[list["Inspection"]] = relationship(back_populates="user", cascade="all, delete-orphan", passive_deletes=True)


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"
    jti: Mapped[str] = mapped_column(sa.String(36), primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(TS, index=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(sa.String(80))
    version: Mapped[str] = mapped_column(sa.String(120))
    backend: Mapped[str] = mapped_column(sa.String(20))
    file_name: Mapped[str] = mapped_column(sa.String(120))
    sha256: Mapped[str] = mapped_column(sa.String(64), unique=True)
    classes: Mapped[list] = mapped_column(sa.JSON)
    input_size: Mapped[int]
    default_confidence: Mapped[float]
    metrics: Mapped[dict | None] = mapped_column(sa.JSON)
    is_active: Mapped[bool] = mapped_column(default=False, server_default=sa.false())
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class BatchJob(Base):
    __tablename__ = "batch_jobs"
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(sa.String(160), default="Fabric Batch Run")
    status: Mapped[str] = mapped_column(sa.String(20), default="completed")
    total_files: Mapped[int] = mapped_column(default=0)
    succeeded_files: Mapped[int] = mapped_column(default=0)
    failed_files: Mapped[int] = mapped_column(default=0)
    total_defects: Mapped[int] = mapped_column(default=0)
    decision_counts: Mapped[dict | None] = mapped_column(sa.JSON)
    failures: Mapped[list | None] = mapped_column(sa.JSON)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(TS)
    inspections: Mapped[list["Inspection"]] = relationship(back_populates="batch_job", lazy="selectin")


class Inspection(Base):
    __tablename__ = "inspections"
    __table_args__ = (
        sa.CheckConstraint("status in ('completed','failed')", name="ck_inspection_status"),
        sa.Index("ix_inspections_user_created", "user_id", "created_at"),
    )
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("users.id", ondelete="CASCADE"))
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("model_versions.id", ondelete="SET NULL"))
    batch_job_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("batch_jobs.id", ondelete="SET NULL"), index=True)
    original_filename: Mapped[str] = mapped_column(sa.String(255))
    status: Mapped[str] = mapped_column(sa.String(12))
    error_message: Mapped[str | None] = mapped_column(sa.String(500))
    confidence_threshold: Mapped[float]
    iou_threshold: Mapped[float]
    image_width: Mapped[int | None]
    image_height: Mapped[int | None]
    detection_count: Mapped[int] = mapped_column(default=0, server_default="0")
    inference_ms: Mapped[float | None]
    is_saved: Mapped[bool] = mapped_column(default=True, server_default=sa.true(), index=True)
    notes: Mapped[str | None] = mapped_column(sa.String(1000))

    # Transparent Quality Decision-Support fields
    decision_recommendation: Mapped[str] = mapped_column(sa.String(16), default="review", server_default="review", index=True)
    decision_severity_score: Mapped[float] = mapped_column(default=0.0, server_default="0")
    decision_reasons: Mapped[list | None] = mapped_column(sa.JSON)
    decision_override: Mapped[str | None] = mapped_column(sa.String(16))
    decision_override_reason: Mapped[str | None] = mapped_column(sa.String(500))
    decision_overridden_at: Mapped[datetime | None] = mapped_column(TS)

    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)
    user: Mapped[User] = relationship(back_populates="inspections", lazy="joined")
    model_version: Mapped[ModelVersion | None] = relationship(lazy="joined")
    batch_job: Mapped[BatchJob | None] = relationship(back_populates="inspections")
    images: Mapped[list["ImageAsset"]] = relationship(back_populates="inspection", cascade="all, delete-orphan", passive_deletes=True, lazy="selectin")
    detections: Mapped[list["Detection"]] = relationship(
        back_populates="inspection",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Detection.confidence.desc()",
        lazy="selectin",
    )


class ImageAsset(Base):
    __tablename__ = "image_assets"
    __table_args__ = (
        sa.UniqueConstraint("inspection_id", "kind", name="uq_asset_kind"),
        sa.CheckConstraint("kind in ('original','annotated','thumbnail')", name="ck_asset_kind"),
    )
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    inspection_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(sa.String(12))
    storage_key: Mapped[str] = mapped_column(sa.String(300), unique=True)
    content_type: Mapped[str] = mapped_column(sa.String(40))
    size_bytes: Mapped[int]
    sha256: Mapped[str] = mapped_column(sa.String(64))
    width: Mapped[int]
    height: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    inspection: Mapped[Inspection] = relationship(back_populates="images")


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (sa.CheckConstraint("confidence >= 0 and confidence <= 1", name="ck_detection_conf"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    class_id: Mapped[int]
    class_name: Mapped[str] = mapped_column(sa.String(40), index=True)
    confidence: Mapped[float]
    x1: Mapped[float]
    y1: Mapped[float]
    x2: Mapped[float]
    y2: Mapped[float]
    inspection: Mapped[Inspection] = relationship(back_populates="detections")


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("users.id", ondelete="CASCADE"), index=True)
    inspection_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("inspections.id", ondelete="SET NULL"))
    batch_job_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("batch_jobs.id", ondelete="SET NULL"))
    report_type: Mapped[str] = mapped_column(sa.String(30))
    file_format: Mapped[str] = mapped_column(sa.String(10))
    parameters: Mapped[dict | None] = mapped_column(sa.JSON)
    row_count: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)


class AgentConversation(Base):
    __tablename__ = "agent_conversations"
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(sa.String(160), default="Fabric Quality Session")
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(TS, default=utcnow, onupdate=utcnow)
    messages: Mapped[list["AgentMessage"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AgentMessage.created_at.asc()",
        lazy="selectin",
    )


class AgentMessage(Base):
    __tablename__ = "agent_messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("agent_conversations.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(sa.String(16))  # "user" | "assistant"
    content: Mapped[str] = mapped_column(sa.Text)
    tool_calls: Mapped[list | None] = mapped_column(sa.JSON)
    citations: Mapped[list | None] = mapped_column(sa.JSON)
    provider_info: Mapped[dict | None] = mapped_column(sa.JSON)
    inspection_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("inspections.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)
    conversation: Mapped[AgentConversation] = relationship(back_populates="messages")


class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"
    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(sa.String(255), unique=True)
    title: Mapped[str] = mapped_column(sa.String(255))
    content_type: Mapped[str] = mapped_column(sa.String(60))
    size_bytes: Mapped[int]
    sha256: Mapped[str] = mapped_column(sa.String(64))
    chunk_count: Mapped[int] = mapped_column(default=0)
    redactions_count: Mapped[int] = mapped_column(default=0)
    uploaded_by_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)


class SystemSetting(Base):
    __tablename__ = "system_settings"
    key: Mapped[str] = mapped_column(sa.String(80), primary_key=True)
    value: Mapped[dict] = mapped_column(sa.JSON)
    updated_at: Mapped[datetime] = mapped_column(TS, default=utcnow, onupdate=utcnow)


class ActivityLog(Base):
    __tablename__ = "activity_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("users.id", ondelete="SET NULL"), index=True)
    action: Mapped[str] = mapped_column(sa.String(60), index=True)
    entity_type: Mapped[str | None] = mapped_column(sa.String(30))
    entity_id: Mapped[str | None] = mapped_column(sa.String(64))
    ip: Mapped[str | None] = mapped_column(sa.String(45))
    details: Mapped[dict | None] = mapped_column(sa.JSON)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)
    user: Mapped[User | None] = relationship(lazy="joined")
