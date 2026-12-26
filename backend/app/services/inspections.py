from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ml.inference import DecisionRuleConfig, draw_detections

from ..core.security import utcnow
from ..models import Detection, ImageAsset, Inspection, SystemSetting, User
from ..schemas import BBox, DecisionOut, DetectionOut, InspectionOut, ModelRef, OwnerRef
from .images import LoadedImage, encode_jpeg, make_thumbnail, safe_filename
from .inference import InferenceService
from .storage import LocalStorage

log = logging.getLogger("textileguard.inspections")


class InferenceFailed(RuntimeError):
    def __init__(self, inspection: Inspection):
        super().__init__("Inference failed")
        self.inspection = inspection


def get_decision_config(db: Session) -> DecisionRuleConfig:
    row = db.get(SystemSetting, "decision_rules")
    if row and isinstance(row.value, dict):
        allowed = {
            "reject_high_conf",
            "reject_total_defects",
            "reject_needle_mark_count",
            "reject_severity_score",
            "uncertainty_margin",
        }
        kwargs = {k: v for k, v in row.value.items() if k in allowed}
        return DecisionRuleConfig(**kwargs)
    return DecisionRuleConfig()


def outcome_of(i: Inspection) -> str:
    if i.status == "failed":
        return "failed"
    return "defects_detected" if i.detection_count > 0 else "no_defects_detected"


def effective_decision(i: Inspection) -> str:
    return i.decision_override or i.decision_recommendation or "review"


def to_out(i: Inspection, with_owner: bool = False) -> InspectionOut:
    counts: dict[str, int] = {}
    for d in i.detections:
        counts[d.class_name] = counts.get(d.class_name, 0) + 1
    mv = i.model_version
    rec = i.decision_recommendation if i.decision_recommendation in ("pass", "review", "reject") else "review"
    eff = i.decision_override if i.decision_override in ("pass", "review", "reject") else rec
    return InspectionOut(
        id=i.id,
        batch_job_id=i.batch_job_id,
        status=i.status,
        outcome=outcome_of(i),
        original_filename=i.original_filename,
        created_at=i.created_at,
        confidence_threshold=i.confidence_threshold,
        iou_threshold=i.iou_threshold,
        image_width=i.image_width,
        image_height=i.image_height,
        detection_count=i.detection_count,
        inference_ms=i.inference_ms,
        is_saved=i.is_saved,
        notes=i.notes,
        error_message=i.error_message,
        detections=[
            DetectionOut(
                id=d.id,
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=BBox(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2),
            )
            for d in i.detections
        ],
        class_counts=counts,
        decision=DecisionOut(
            recommendation=rec,
            effective_decision=eff,
            severity_score=float(i.decision_severity_score or 0.0),
            reasons=list(i.decision_reasons or []),
            override=i.decision_override,
            override_reason=i.decision_override_reason,
            overridden_at=i.decision_overridden_at,
        ),
        model=ModelRef(id=mv.id, name=mv.name, version=mv.version, sha256=mv.sha256) if mv else None,
        owner=OwnerRef.model_validate(i.user) if with_owner else None,
        image_urls={a.kind: f"/api/v1/inspections/{i.id}/images/{a.kind}" for a in i.images},
    )


def _asset(storage: LocalStorage, i: Inspection, kind: str, data: bytes, content_type: str, ext: str, w: int, h: int, written: list[str]) -> ImageAsset:
    key = f"inspections/{i.user_id}/{i.id}/{kind}.{ext}"
    storage.put(key, data, content_type)
    written.append(key)
    return ImageAsset(
        inspection_id=i.id,
        kind=kind,
        storage_key=key,
        content_type=content_type,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        width=w,
        height=h,
    )


def run_inspection(
    db: Session,
    user: User,
    filename: str,
    raw: bytes,
    img: LoadedImage,
    conf: float | None,
    iou: float | None,
    service: InferenceService,
    storage: LocalStorage,
    model_version_id: uuid.UUID | None,
    batch_job_id: uuid.UUID | None = None,
    auto_save: bool = True,
    mode: str = "standard",
) -> Inspection:
    conf = service.default_conf if conf is None else conf
    iou = service.nms_iou if iou is None else iou
    dec_cfg = get_decision_config(db)
    insp = Inspection(
        id=uuid.uuid4(),
        user_id=user.id,
        model_version_id=model_version_id,
        batch_job_id=batch_job_id,
        original_filename=safe_filename(filename),
        status="completed",
        confidence_threshold=conf,
        iou_threshold=iou,
        image_width=img.width,
        image_height=img.height,
        is_saved=auto_save,
    )
    written: list[str] = []
    try:
        try:
            result = service.predict(img.rgb, conf=conf, iou=iou, decision_config=dec_cfg, mode=mode)
        except Exception:
            log.exception("Inference failed for inspection %s", insp.id)
            insp.status = "failed"
            insp.is_saved = False
            insp.error_message = "The vision model could not process this image."
            insp.decision_recommendation = "review"
            insp.decision_reasons = ["Inference error occurred; manual inspection required."]
            db.add(insp)
            db.flush()
            db.add(_asset(storage, insp, "original", raw, img.content_type, img.ext, img.width, img.height, written))
            db.commit()
            db.refresh(insp)
            raise InferenceFailed(insp)

        raw_dets = result["raw_detections"]
        dec = result["decision"]
        insp.inference_ms = result["inference_ms"]
        insp.detection_count = len(raw_dets)
        insp.decision_recommendation = dec["recommendation"]
        insp.decision_severity_score = dec["severity_score"]
        insp.decision_reasons = dec["reasons"]

        db.add(insp)
        db.flush()
        thumb, tw, th = make_thumbnail(img.rgb)
        ann = encode_jpeg(draw_detections(img.rgb, raw_dets))
        db.add_all([
            _asset(storage, insp, "original", raw, img.content_type, img.ext, img.width, img.height, written),
            _asset(storage, insp, "annotated", ann, "image/jpeg", "jpg", img.width, img.height, written),
            _asset(storage, insp, "thumbnail", thumb, "image/jpeg", "jpg", tw, th, written),
        ])
        db.add_all([
            Detection(
                inspection_id=insp.id,
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=min(max(d.confidence, 0.0), 1.0),
                x1=d.x1,
                y1=d.y1,
                x2=d.x2,
                y2=d.y2,
            )
            for d in raw_dets
        ])
        db.commit()
        db.refresh(insp)
        return insp
    except InferenceFailed:
        raise
    except Exception:
        db.rollback()
        for k in written:
            try:
                storage.delete(k)
            except Exception:
                pass
        raise


def delete_inspection(db: Session, insp: Inspection, storage: LocalStorage) -> None:
    keys = [a.storage_key for a in insp.images]
    db.delete(insp)
    db.commit()
    for k in keys:
        try:
            storage.delete(k)
        except Exception:
            pass


def purge_drafts(db: Session, storage: LocalStorage, ttl_hours: int) -> int:
    cutoff = utcnow() - timedelta(hours=ttl_hours)
    old = db.scalars(select(Inspection).where(Inspection.is_saved.is_(False), Inspection.created_at < cutoff)).unique().all()
    for i in old:
        delete_inspection(db, i, storage)
    return len(old)


def filtered_query(
    user_id: uuid.UUID | None,
    search: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    defect_class: str | None = None,
    status: str | None = None,
    outcome: str | None = None,
    decision: str | None = None,
    include_drafts: bool = False,
    owner_id: uuid.UUID | None = None,
):
    q = select(Inspection)
    uid = user_id or owner_id
    if uid:
        q = q.where(Inspection.user_id == uid)
    if not include_drafts:
        q = q.where(Inspection.is_saved.is_(True))
    if search:
        q = q.where(func.lower(Inspection.original_filename).contains(search.lower().replace("%", "")))
    if date_from:
        q = q.where(Inspection.created_at >= date_from)
    if date_to:
        q = q.where(Inspection.created_at <= date_to)
    if status:
        q = q.where(Inspection.status == status)
    if outcome == "defects_detected":
        q = q.where(Inspection.status == "completed", Inspection.detection_count > 0)
    elif outcome == "no_defects_detected":
        q = q.where(Inspection.status == "completed", Inspection.detection_count == 0)
    elif outcome == "failed":
        q = q.where(Inspection.status == "failed")
    if decision in ("pass", "review", "reject"):
        q = q.where(func.coalesce(Inspection.decision_override, Inspection.decision_recommendation) == decision)
    if defect_class:
        q = q.where(Inspection.id.in_(select(Detection.inspection_id).where(Detection.class_name == defect_class)))
    return q
