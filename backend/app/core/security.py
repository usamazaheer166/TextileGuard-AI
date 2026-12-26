from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from .config import get_settings

DUMMY_HASH = bcrypt.hashpw(b"textileguard-timing-pad", bcrypt.gensalt()).decode()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed: str | None) -> bool:
    target = (hashed or DUMMY_HASH).encode("utf-8")
    try:
        return bcrypt.checkpw(password.encode("utf-8"), target) and hashed is not None
    except ValueError:
        return False


def password_problem(password: str, email: str = "") -> str | None:
    if len(password) < 8:
        return "Password must be at least 8 characters."
    if len(password) > 72:
        return "Password must be at most 72 characters."
    if not any(c.isalpha() for c in password) or not any(c.isdigit() for c in password):
        return "Password must contain at least one letter and one number."
    local = email.split("@")[0].lower() if "@" in email else ""
    if local and len(local) >= 3 and local in password.lower():
        return "Password must not contain your email name."
    return None


def create_access_token(user_id: uuid.UUID) -> tuple[str, str, datetime]:
    s = get_settings()
    now = utcnow()
    exp = now + timedelta(minutes=s.access_token_minutes)
    jti = str(uuid.uuid4())
    payload = {
        "sub": str(user_id),
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, s.secret_key, algorithm="HS256")
    return token, jti, exp


def decode_access_token(token: str) -> dict:
    s = get_settings()
    return jwt.decode(token, s.secret_key, algorithms=["HS256"])
