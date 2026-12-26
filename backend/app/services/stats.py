from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..core.security import utcnow
from ..models import BatchJob, Detection, Inspection, KnowledgeDocument, User


def summary(db: Session, user_id: uuid.UUID | None = None, date_from: datetime | None = None, date_to: datetime | None = None) -> dict:
    base = [Inspection.is_saved.is_(True)]
    if user_id:
        base.append(Inspection.user_id == user_id)
    if date_from:
        base.append(Inspection.created_at >= date_from)
    if date_to:
        base.append(Inspection.created_at <= date_to)
    ok = base + [Inspection.status == "completed"]

    total = db.scalar(select(func.count()).select_from(Inspection).where(*ok)) or 0
    with_def = db.scalar(select(func.count()).select_from(Inspection).where(*ok, Inspection.detection_count > 0)) or 0
    defects = db.scalar(select(func.coalesce(func.sum(Inspection.detection_count), 0)).where(*ok)) or 0
    failed = db.scalar(select(func.count()).select_from(Inspection).where(*base, Inspection.status == "failed")) or 0
    avg_ms = db.scalar(select(func.avg(Inspection.inference_ms)).where(*ok))

    by_class = db.execute(
        select(Detection.class_name, func.count(), func.avg(Detection.confidence))
        .join(Inspection)
        .where(*ok)
        .group_by(Detection.class_name)
        .order_by(func.count().desc())
    ).all()

    eff_dec = func.coalesce(Inspection.decision_override, Inspection.decision_recommendation)
    dec_rows = db.execute(select(eff_dec, func.count()).where(*ok).group_by(eff_dec)).all()
    dec_dist = {"pass": 0, "review": 0, "reject": 0}
    for k, v in dec_rows:
        if k in dec_dist:
            dec_dist[k] = int(v)

    day = func.date(Inspection.created_at)
    trend = db.execute(
        select(day, func.count(), func.coalesce(func.sum(Inspection.detection_count), 0))
        .where(*ok)
        .group_by(day)
        .order_by(day)
    ).all()

    batch_q = select(func.count()).select_from(BatchJob)
    if user_id:
        batch_q = batch_q.where(BatchJob.user_id == user_id)
    batch_count = db.scalar(batch_q) or 0
    kb_count = db.scalar(select(func.count()).select_from(KnowledgeDocument)) or 0

    return {
        "inspections": total,
        "inspections_with_defects": with_def,
        "inspections_without_defects": total - with_def,
        "failed_inspections": failed,
        "defects_detected": int(defects),
        "defect_rate_pct": round(100.0 * with_def / total, 1) if total else 0.0,
        "average_inference_ms": round(float(avg_ms), 1) if avg_ms else None,
        "batch_jobs": int(batch_count),
        "knowledge_documents": int(kb_count),
        "decision_distribution": dec_dist,
        "defect_distribution": [
            {"class_name": c, "count": int(n), "average_confidence": round(float(a), 3)}
            for c, n, a in by_class
        ],
        "trend": [
            {"date": str(d), "inspections": int(n), "defects": int(s)}
            for d, n, s in trend
        ],
    }


def admin_summary(db: Session) -> dict:
    now = utcnow()
    out = summary(db)
    out["users_total"] = db.scalar(select(func.count()).select_from(User)) or 0
    out["users_active"] = db.scalar(select(func.count()).select_from(User).where(User.is_active.is_(True))) or 0
    out["new_users_30d"] = db.scalar(select(func.count()).select_from(User).where(User.created_at >= now - timedelta(days=30))) or 0
    out["inspections_7d"] = db.scalar(select(func.count()).select_from(Inspection).where(Inspection.is_saved.is_(True), Inspection.created_at >= now - timedelta(days=7))) or 0
    top = db.execute(
        select(User.id, User.email, User.full_name, func.count(Inspection.id))
        .join(Inspection, Inspection.user_id == User.id)
        .where(Inspection.is_saved.is_(True))
        .group_by(User.id)
        .order_by(func.count(Inspection.id).desc())
        .limit(5)
    ).all()
    out["top_users"] = [{"id": str(i), "email": e, "full_name": n, "inspections": int(c)} for i, e, n, c in top]
    return out
