from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..db.session import get_db

router = APIRouter(tags=["system"])

DISCLAIMER = (
    "TextileGuard AI is an intelligent fabric inspection platform trained on FabriD V5 (CC BY 4.0). "
    "Detection confidence reflects per-box model score rather than universal certification; "
    "quality decisions (Pass / Review / Reject) are project-defined configurable rules."
)


def _read_json_safe(path: Path) -> dict | None:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@router.get("/health")
def health():
    return {"status": "ok", "service": "textileguard-ai-api"}


@router.get("/health/ready")
def ready(request: Request, db: Session = Depends(get_db)):
    checks = {
        "database": False,
        "model": getattr(request.app.state, "inference", None) is not None,
        "rag_index": getattr(request.app.state, "rag", None) is not None,
    }
    try:
        db.execute(text("select 1"))
        checks["database"] = True
    except Exception:
        pass
    ok = checks["database"] and checks["model"]
    return JSONResponse(status_code=200 if ok else 503, content={"status": "ready" if ok else "degraded", "checks": checks})


@router.get("/api/v1/model")
def public_model_info(request: Request):
    s = get_settings()
    reports_dir = Path(s.reports_dir)
    comparison = _read_json_safe(reports_dir / "evaluation" / "model_comparison.json")
    accuracy_boost = _read_json_safe(reports_dir / "evaluation" / "accuracy_boost_study.json")
    efficientnet_metrics = _read_json_safe(Path(s.model_dir).parent / "efficientnet_b0" / "metrics.json")
    fabrid_audit = _read_json_safe(reports_dir / "dataset_audit" / "fabrid_audit.json")
    dme_audit = _read_json_safe(reports_dir / "dataset_audit" / "dme_audit.json")
    if dme_audit and "records" in dme_audit:
        dme_audit = {k: v for k, v in dme_audit.items() if k != "records"}

    svc = getattr(request.app.state, "inference", None)
    if svc is None:
        return {"loaded": False, "disclaimer": DISCLAIMER, "comparison": comparison}
    i = request.app.state.model_info
    return {
        "loaded": True,
        "name": i["name"],
        "version": i["version"],
        "backend": i["backend"],
        "file_name": i["file_name"],
        "file_size_mb": i.get("file_size_mb"),
        "sha256": i["sha256"],
        "classes": svc.classes,
        "input_size": i["input_size"],
        "default_confidence": svc.default_conf,
        "default_confidence_validated": i["default_confidence_validated"],
        "validation_metrics": i.get("validation_metrics"),
        "test_metrics": i.get("test_metrics"),
        "per_class_test": i.get("per_class_test"),
        "training": i.get("training"),
        "dataset": i.get("dataset"),
        "comparison": comparison,
        "accuracy_boost": accuracy_boost,
        "efficientnet_b0": efficientnet_metrics,
        "dataset_audit": {"fabrid_v5": fabrid_audit, "dme_fabric": dme_audit},
        "disclaimer": DISCLAIMER,
        "max_upload_mb": s.max_upload_mb,
        "max_batch_files": s.max_batch_files,
    }
