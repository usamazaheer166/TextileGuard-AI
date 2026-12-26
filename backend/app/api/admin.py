from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..core.security import hash_password, password_problem
from ..db.session import get_db
from ..models import ActivityLog, Inspection, ModelVersion, Role, User
from ..schemas import AdminUserCreate, AdminUserUpdate, InspectionOut, Page, UserOut
from ..services import reporting, stats
from ..services.activity import log_activity
from ..services.inspections import filtered_query, to_out
from .auth import user_out
from .deps import require_admin

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.get("/stats")
def admin_stats(request: Request, db: Session = Depends(get_db)):
    out = stats.admin_summary(db)
    out["model"] = _model_status(request, db)
    return out


@router.get("/users", response_model=Page[UserOut])
def list_users(
    search: str | None = Query(None, max_length=100),
    role: str | None = Query(None, pattern="^(admin|user)$"),
    is_active: bool | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    q = select(User)
    if search:
        like = f"%{search.lower().replace('%', '')}%"
        q = q.where(or_(func.lower(User.email).like(like), func.lower(User.full_name).like(like)))
    if role:
        q = q.join(Role, Role.id == User.role_id).where(Role.name == role)
    if is_active is not None:
        q = q.where(User.is_active.is_(is_active))
    total = db.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = db.scalars(q.order_by(User.created_at.desc()).offset((page - 1) * page_size).limit(page_size)).unique().all()
    return Page(items=[user_out(u) for u in rows], total=total, page=page, page_size=page_size)


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: AdminUserCreate, request: Request, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    email = body.email.lower()
    if (p := password_problem(body.password, email)):
        raise HTTPException(422, p)
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists.")
    u = User(
        email=email,
        full_name=body.full_name,
        password_hash=hash_password(body.password),
        role_id=db.scalar(select(Role.id).where(Role.name == body.role)),
    )
    db.add(u)
    db.flush()
    log_activity(db, admin, "admin.user_create", request, "user", str(u.id), {"role": body.role})
    db.commit()
    db.refresh(u)
    return user_out(u)


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: uuid.UUID, body: AdminUserUpdate, request: Request, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "User not found.")
    if u.id == admin.id and (body.is_active is False or (body.role and body.role != "admin")):
        raise HTTPException(409, "You cannot disable or demote your own account.")
    if u.role.name == "admin" and (body.is_active is False or body.role == "user"):
        others = db.scalar(select(func.count()).select_from(User).join(Role).where(Role.name == "admin", User.is_active.is_(True), User.id != u.id)) or 0
        if others == 0:
            raise HTTPException(409, "At least one active administrator is required.")
    if body.role:
        u.role_id = db.scalar(select(Role.id).where(Role.name == body.role))
        db.flush()
        db.refresh(u)
    if body.is_active is not None:
        u.is_active = body.is_active
    if body.full_name:
        u.full_name = " ".join(body.full_name.split())
    log_activity(db, admin, "admin.user_update", request, "user", str(u.id), body.model_dump(exclude_none=True))
    db.commit()
    return user_out(u)


@router.get("/inspections", response_model=Page[InspectionOut])
def all_inspections(
    search: str | None = None,
    owner_id: uuid.UUID | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    defect_class: str | None = None,
    outcome: str | None = Query(None, pattern="^(defects_detected|no_defects_detected|failed)$"),
    decision: str | None = Query(None, pattern="^(pass|review|reject)$"),
    include_drafts: bool = False,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    q = filtered_query(None, search, date_from, date_to, defect_class, None, outcome, decision, include_drafts, owner_id=owner_id)
    total = db.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = db.scalars(q.order_by(Inspection.created_at.desc()).offset((page - 1) * page_size).limit(page_size)).unique().all()
    return Page(items=[to_out(r, with_owner=True) for r in rows], total=total, page=page, page_size=page_size)


@router.get("/activity")
def activity(action: str | None = Query(None, max_length=60), user_id: uuid.UUID | None = None, page: int = Query(1, ge=1), page_size: int = Query(30, ge=1, le=200), db: Session = Depends(get_db)):
    q = select(ActivityLog)
    if action:
        q = q.where(ActivityLog.action == action)
    if user_id:
        q = q.where(ActivityLog.user_id == user_id)
    total = db.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = db.scalars(q.order_by(ActivityLog.created_at.desc()).offset((page - 1) * page_size).limit(page_size)).unique().all()
    items = [
        {"id": r.id, "action": r.action, "user_email": r.user.email if r.user else None, "entity_type": r.entity_type, "entity_id": r.entity_id, "ip": r.ip, "created_at": r.created_at, "details": r.details}
        for r in rows
    ]
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def _model_status(request: Request, db: Session) -> dict:
    svc = getattr(request.app.state, "inference", None)
    active = db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
    return {"loaded": svc is not None, "active_version_id": str(active.id) if active else None, **(request.app.state.model_info if svc else {})}


@router.get("/model")
def model_status(request: Request, db: Session = Depends(get_db)):
    return _model_status(request, db)


@router.get("/reports/inspections.csv")
def all_inspections_csv(request: Request, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.scalars(filtered_query(None, include_drafts=False).order_by(Inspection.created_at.desc()).limit(20000)).unique().all()
    log_activity(db, admin, "admin.export_inspections", request, details={"rows": len(rows)})
    db.commit()
    return Response(reporting.inspections_csv(rows, with_owner=True), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="textileguard-all-inspections.csv"'})


@router.get("/reports/activity.csv")
def activity_csv(request: Request, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.scalars(select(ActivityLog).order_by(ActivityLog.created_at.desc()).limit(20000)).unique().all()
    log_activity(db, admin, "admin.export_activity", request, details={"rows": len(rows)})
    db.commit()
    return Response(reporting.activity_csv(rows), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="textileguard-activity.csv"'})
