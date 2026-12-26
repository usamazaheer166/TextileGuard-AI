from __future__ import annotations

from fastapi import Request
from sqlalchemy.orm import Session

from ..models import ActivityLog, User


def log_activity(
    db: Session,
    user: User | None,
    action: str,
    request: Request | None = None,
    entity_type: str | None = None,
    entity_id: str | None = None,
    details: dict | None = None,
) -> None:
    ip = None
    if request and request.client:
        ip = request.client.host
    db.add(
        ActivityLog(
            user_id=user.id if user else None,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            ip=ip,
            details=details,
        )
    )
