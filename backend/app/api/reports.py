from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.session import get_db
from ..models import Inspection, Report, User
from ..services import reporting, stats
from ..services.inspections import filtered_query
from .deps import get_current_user

router = APIRouter(prefix="/reports", tags=["reports"])
MAX_ROWS = 20000


@router.get("/summary")
def my_summary(date_from: datetime | None = None, date_to: datetime | None = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return stats.summary(db, user.id, date_from, date_to)


@router.get("/history.csv")
def history_csv(
    search: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    defect_class: str | None = None,
    outcome: str | None = Query(None, pattern="^(defects_detected|no_defects_detected|failed)$"),
    decision: str | None = Query(None, pattern="^(pass|review|reject)$"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = filtered_query(user.id, search, date_from, date_to, defect_class, None, outcome, decision, include_drafts=False)
    rows = db.scalars(q.order_by(Inspection.created_at.desc()).limit(MAX_ROWS)).unique().all()
    db.add(Report(user_id=user.id, report_type="history", file_format="csv", row_count=len(rows)))
    db.commit()
    return Response(reporting.inspections_csv(rows), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="textileguard-history.csv"'})


@router.get("/summary.pdf")
def summary_pdf(request: Request, date_from: datetime | None = None, date_to: datetime | None = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = stats.summary(db, user.id, date_from, date_to)
    period = f"{date_from.date() if date_from else 'All-Time'} to {date_to.date() if date_to else 'Today'} · {user.full_name}"
    data = reporting.summary_pdf(s, "Quality Inspection Summary", period, getattr(request.app.state, "model_info", None))
    db.add(Report(user_id=user.id, report_type="summary", file_format="pdf", row_count=s["inspections"]))
    db.commit()
    return Response(data, media_type="application/pdf", headers={"Content-Disposition": 'attachment; filename="textileguard-summary.pdf"'})


@router.get("")
def my_report_log(limit: int = Query(30, ge=1, le=100), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Report).where(Report.user_id == user.id).order_by(Report.created_at.desc()).limit(limit)).all()
    return [
        {
            "id": str(r.id),
            "type": r.report_type,
            "format": r.file_format,
            "rows": r.row_count,
            "created_at": r.created_at,
            "inspection_id": str(r.inspection_id) if r.inspection_id else None,
            "batch_job_id": str(r.batch_job_id) if r.batch_job_id else None,
        }
        for r in rows
    ]
