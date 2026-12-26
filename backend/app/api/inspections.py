from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.security import utcnow
from ..db.session import get_db
from ..models import BatchJob, Inspection, Report, User
from ..schemas import BatchJobOut, InspectionOut, InspectionPatch, Page
from ..services import reporting
from ..services.activity import log_activity
from ..services.images import ImageError, load_image
from ..services.inference import InferenceService
from ..services.inspections import InferenceFailed, delete_inspection, filtered_query, run_inspection, to_out
from ..services.storage import LocalStorage, get_storage
from .deps import get_current_user, get_inference, get_inspection_for

router = APIRouter(prefix="/inspections", tags=["inspections"])


def _read_upload(file: UploadFile) -> bytes:
    limit = get_settings().max_upload_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File exceeds {get_settings().max_upload_mb} MB limit.")
    return data


def _analyse(
    db: Session,
    user: User,
    file: UploadFile,
    conf: float | None,
    iou: float | None,
    svc: InferenceService,
    storage: LocalStorage,
    request: Request,
    batch_job_id: uuid.UUID | None = None,
    auto_save: bool = True,
    mode: str = "standard",
) -> Inspection:
    raw = _read_upload(file)
    try:
        img = load_image(raw, get_settings().max_image_pixels)
    except ImageError as e:
        raise HTTPException(422, str(e))
    insp = run_inspection(
        db,
        user,
        file.filename or "fabric_sample.jpg",
        raw,
        img,
        conf,
        iou,
        svc,
        storage,
        getattr(request.app.state, "model_version_id", None),
        batch_job_id=batch_job_id,
        auto_save=auto_save,
        mode=mode,
    )
    log_activity(db, user, "inspection.create", request, "inspection", str(insp.id), {"detections": insp.detection_count, "decision": insp.decision_recommendation, "mode": mode})
    db.commit()
    return insp


@router.post("", response_model=InspectionOut, status_code=201)
def create_inspection(
    request: Request,
    file: UploadFile = File(...),
    confidence: float | None = Form(None, ge=0.05, le=0.95),
    iou: float | None = Form(None, ge=0.1, le=0.9),
    auto_save: bool = Form(True),
    mode: str = Form("standard"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    svc: InferenceService = Depends(get_inference),
    storage: LocalStorage = Depends(get_storage),
):
    safe_mode = "high_precision" if mode == "high_precision" else "standard"
    try:
        return to_out(_analyse(db, user, file, confidence, iou, svc, storage, request, auto_save=auto_save, mode=safe_mode))
    except InferenceFailed as e:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": e.inspection.error_message, "inspection_id": str(e.inspection.id), "outcome": "failed"},
        )


@router.post("/batch", response_model=BatchJobOut, status_code=201)
def create_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    batch_name: str = Form("Fabric Batch Inspection"),
    confidence: float | None = Form(None, ge=0.05, le=0.95),
    iou: float | None = Form(None, ge=0.1, le=0.9),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    svc: InferenceService = Depends(get_inference),
    storage: LocalStorage = Depends(get_storage),
):
    s = get_settings()
    if not files or len(files) > s.max_batch_files:
        raise HTTPException(422, f"Upload between 1 and {s.max_batch_files} images.")

    batch = BatchJob(
        id=uuid.uuid4(),
        user_id=user.id,
        name=(batch_name or "Fabric Batch Inspection").strip()[:160],
        status="processing",
        total_files=len(files),
        decision_counts={"pass": 0, "review": 0, "reject": 0},
        failures=[],
    )
    db.add(batch)
    db.commit()

    items, failures = [], []
    dec_counts = {"pass": 0, "review": 0, "reject": 0}
    total_defects = 0

    for f in files:
        try:
            insp = _analyse(db, user, f, confidence, iou, svc, storage, request, batch_job_id=batch.id, auto_save=True)
            items.append(to_out(insp))
            total_defects += insp.detection_count
            rec = insp.decision_recommendation if insp.decision_recommendation in dec_counts else "review"
            dec_counts[rec] += 1
        except HTTPException as e:
            failures.append({"filename": f.filename or "unknown", "error": str(e.detail), "status_code": e.status_code})
        except InferenceFailed as e:
            failures.append({"filename": f.filename or "unknown", "error": e.inspection.error_message, "inspection_id": str(e.inspection.id), "status_code": 502})

    batch.succeeded_files = len(items)
    batch.failed_files = len(failures)
    batch.total_defects = total_defects
    batch.decision_counts = dec_counts
    batch.failures = failures
    batch.status = "completed" if items else "failed"
    batch.completed_at = utcnow()
    log_activity(db, user, "batch.create", request, "batch_job", str(batch.id), {"total": len(files), "succeeded": len(items), "failed": len(failures)})
    db.commit()
    db.refresh(batch)

    return BatchJobOut(
        id=batch.id,
        name=batch.name,
        status=batch.status,
        total_files=batch.total_files,
        succeeded_files=batch.succeeded_files,
        failed_files=batch.failed_files,
        total_defects=batch.total_defects,
        decision_counts=dec_counts,
        failures=failures,
        created_at=batch.created_at,
        completed_at=batch.completed_at,
        items=items,
    )


@router.get("/batches", response_model=list[BatchJobOut])
def list_batches(limit: int = Query(20, ge=1, le=100), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(BatchJob).where(BatchJob.user_id == user.id).order_by(BatchJob.created_at.desc()).limit(limit)).unique().all()
    return [
        BatchJobOut(
            id=b.id,
            name=b.name,
            status=b.status,
            total_files=b.total_files,
            succeeded_files=b.succeeded_files,
            failed_files=b.failed_files,
            total_defects=b.total_defects,
            decision_counts=b.decision_counts or {"pass": 0, "review": 0, "reject": 0},
            failures=b.failures or [],
            created_at=b.created_at,
            completed_at=b.completed_at,
            items=[to_out(i) for i in b.inspections],
        )
        for b in rows
    ]


@router.get("/batches/{batch_id}/export.xlsx")
def export_batch_excel(batch_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    b = db.get(BatchJob, batch_id)
    if not b or (b.user_id != user.id and user.role.name != "admin"):
        raise HTTPException(404, "Batch job not found.")
    data = reporting.batch_excel(b, b.inspections)
    db.add(Report(user_id=user.id, batch_job_id=b.id, report_type="batch", file_format="xlsx", row_count=len(b.inspections)))
    db.commit()
    return Response(
        data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="batch-{b.id}.xlsx"'},
    )


@router.get("/batches/{batch_id}/export.csv")
def export_batch_csv(batch_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    b = db.get(BatchJob, batch_id)
    if not b or (b.user_id != user.id and user.role.name != "admin"):
        raise HTTPException(404, "Batch job not found.")
    data = reporting.inspections_csv(b.inspections)
    db.add(Report(user_id=user.id, batch_job_id=b.id, report_type="batch", file_format="csv", row_count=len(b.inspections)))
    db.commit()
    return Response(
        data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="batch-{b.id}.csv"'},
    )


@router.get("", response_model=Page[InspectionOut])
def list_inspections(
    search: str | None = Query(None, max_length=100),
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    defect_class: str | None = Query(None, max_length=40),
    status_: str | None = Query(None, alias="status", pattern="^(completed|failed)$"),
    outcome: str | None = Query(None, pattern="^(defects_detected|no_defects_detected|failed)$"),
    decision: str | None = Query(None, pattern="^(pass|review|reject)$"),
    include_drafts: bool = False,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = filtered_query(user.id, search, date_from, date_to, defect_class, status_, outcome, decision, include_drafts)
    total = db.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = db.scalars(q.order_by(Inspection.created_at.desc()).offset((page - 1) * page_size).limit(page_size)).unique().all()
    return Page(items=[to_out(r) for r in rows], total=total, page=page, page_size=page_size)


@router.get("/{inspection_id}", response_model=InspectionOut)
def get_inspection(inspection_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return to_out(get_inspection_for(db, inspection_id, user), with_owner=user.role.name == "admin")


@router.patch("/{inspection_id}", response_model=InspectionOut)
def patch_inspection(inspection_id: uuid.UUID, body: InspectionPatch, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    insp = get_inspection_for(db, inspection_id, user)
    if body.is_saved is not None:
        if body.is_saved and insp.status == "failed":
            raise HTTPException(status.HTTP_409_CONFLICT, "Failed inspection cannot be saved.")
        insp.is_saved = body.is_saved
    if body.notes is not None:
        insp.notes = body.notes.strip() or None
    if body.clear_override:
        insp.decision_override = None
        insp.decision_override_reason = None
        insp.decision_overridden_at = None
    elif body.decision_override is not None:
        insp.decision_override = body.decision_override
        insp.decision_override_reason = (body.decision_override_reason or "Manual quality review override").strip()
        insp.decision_overridden_at = utcnow()
    log_activity(db, user, "inspection.update", request, "inspection", str(insp.id), body.model_dump(exclude_none=True))
    db.commit()
    return to_out(insp)


@router.delete("/{inspection_id}", status_code=204)
def remove_inspection(inspection_id: uuid.UUID, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db), storage: LocalStorage = Depends(get_storage)):
    insp = get_inspection_for(db, inspection_id, user)
    log_activity(db, user, "inspection.delete", request, "inspection", str(insp.id), {"owner": str(insp.user_id)})
    delete_inspection(db, insp, storage)
    return Response(status_code=204)


@router.get("/{inspection_id}/images/{kind}")
def get_image(inspection_id: uuid.UUID, kind: str, download: bool = False, user: User = Depends(get_current_user), db: Session = Depends(get_db), storage: LocalStorage = Depends(get_storage)):
    insp = get_inspection_for(db, inspection_id, user)
    asset = next((a for a in insp.images if a.kind == kind), None)
    if asset is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image asset not found.")
    try:
        data = storage.get(asset.storage_key)
    except Exception:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image file missing from storage.")
    stem = insp.original_filename.rsplit(".", 1)[0][:80] or "fabric"
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{stem}_{kind}.{asset.storage_key.rsplit(".", 1)[-1]}"'
    return Response(content=data, media_type=asset.content_type, headers=headers)


@router.get("/{inspection_id}/report.pdf")
def inspection_report_pdf(inspection_id: uuid.UUID, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db), storage: LocalStorage = Depends(get_storage)):
    insp = get_inspection_for(db, inspection_id, user)
    ann = next((a for a in insp.images if a.kind == "annotated"), None)
    data = reporting.inspection_pdf(insp, storage.get(ann.storage_key) if ann else None, getattr(request.app.state, "model_info", None))
    db.add(Report(user_id=user.id, inspection_id=insp.id, report_type="inspection", file_format="pdf", row_count=len(insp.detections)))
    db.commit()
    return Response(data, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="inspection-{insp.id}.pdf"'})


@router.get("/{inspection_id}/report.csv")
def inspection_report_csv(inspection_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    insp = get_inspection_for(db, inspection_id, user)
    data = reporting.inspections_csv([insp])
    db.add(Report(user_id=user.id, inspection_id=insp.id, report_type="inspection", file_format="csv", row_count=max(len(insp.detections), 1)))
    db.commit()
    return Response(data, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="inspection-{insp.id}.csv"'})
