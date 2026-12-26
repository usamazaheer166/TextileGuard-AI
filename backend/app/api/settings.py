from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from ..db.session import get_db
from ..models import SystemSetting, User
from ..schemas import DecisionSettingsIn
from ..services.activity import log_activity
from ..services.inspections import get_decision_config
from .deps import get_current_user

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/decision-rules")
def read_decision_rules(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    cfg = get_decision_config(db)
    return {
        "rules": cfg.to_dict(),
        "note": "Project-defined configurable quality decision thresholds. Not a universal textile-industry certification.",
    }


@router.put("/decision-rules")
def update_decision_rules(body: DecisionSettingsIn, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    payload = body.model_dump()
    row = db.get(SystemSetting, "decision_rules")
    if row is None:
        row = SystemSetting(key="decision_rules", value=payload)
        db.add(row)
    else:
        row.value = payload
    log_activity(db, user, "settings.decision_rules_update", request, "system_setting", "decision_rules", payload)
    db.commit()
    return {"rules": get_decision_config(db).to_dict(), "updated": True}
