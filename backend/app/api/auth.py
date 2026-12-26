from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.security import create_access_token, ensure_utc, hash_password, password_problem, utcnow, verify_password
from ..db.session import get_db
from ..models import RevokedToken, Role, User
from ..schemas import LoginIn, PasswordChange, ProfileUpdate, RegisterIn, TokenOut, UserOut
from ..services.activity import log_activity
from .deps import get_current_user, get_token_payload

router = APIRouter(prefix="/auth", tags=["auth"])


def user_out(u: User) -> UserOut:
    return UserOut(
        id=u.id,
        email=u.email,
        full_name=u.full_name,
        role=u.role.name,
        is_active=u.is_active,
        created_at=u.created_at,
        last_login_at=u.last_login_at,
    )


def token_response(u: User) -> TokenOut:
    token, _, _ = create_access_token(u.id)
    return TokenOut(access_token=token, expires_in=get_settings().access_token_minutes * 60, user=user_out(u))


@router.post("/register", response_model=TokenOut, status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    s = get_settings()
    if not s.allow_registration:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Registration is disabled.")
    email = body.email.lower()
    if (p := password_problem(body.password, email)):
        raise HTTPException(422, p)
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists.")
    role = db.scalar(select(Role).where(Role.name == "user"))
    u = User(email=email, full_name=body.full_name, password_hash=hash_password(body.password), role_id=role.id, last_login_at=utcnow())
    db.add(u)
    db.flush()
    log_activity(db, u, "user.register", request, "user", str(u.id))
    db.commit()
    db.refresh(u)
    return token_response(u)


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    s = get_settings()
    u = db.scalar(select(User).where(User.email == body.email.lower()))
    if u and (lu := ensure_utc(u.locked_until)) and lu > utcnow():
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many failed sign-ins. Try again in a few minutes.")
    if not verify_password(body.password, u.password_hash if u else None):
        if u:
            u.failed_login_count += 1
            if u.failed_login_count >= s.login_max_attempts:
                u.locked_until = utcnow() + timedelta(minutes=s.lockout_minutes)
                u.failed_login_count = 0
                log_activity(db, u, "user.locked", request, "user", str(u.id))
            log_activity(db, u, "user.login_failed", request, "user", str(u.id))
            db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password.")
    if not u.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account is disabled.")
    u.failed_login_count, u.locked_until, u.last_login_at = 0, None, utcnow()
    log_activity(db, u, "user.login", request, "user", str(u.id))
    db.commit()
    return token_response(u)


@router.post("/logout", status_code=204)
def logout(request: Request, payload: dict = Depends(get_token_payload), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not db.get(RevokedToken, payload["jti"]):
        db.add(RevokedToken(jti=payload["jti"], expires_at=datetime.fromtimestamp(payload["exp"], timezone.utc)))
    log_activity(db, user, "user.logout", request, "user", str(user.id))
    db.commit()
    return Response(status_code=204)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user_out(user)


@router.patch("/me", response_model=UserOut)
def update_me(body: ProfileUpdate, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user.full_name = " ".join(body.full_name.split())
    log_activity(db, user, "user.profile_update", request, "user", str(user.id))
    db.commit()
    return user_out(user)


@router.post("/change-password", status_code=204)
def change_password(body: PasswordChange, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Current password is incorrect.")
    if (p := password_problem(body.new_password, user.email)):
        raise HTTPException(422, p)
    user.password_hash = hash_password(body.new_password)
    log_activity(db, user, "user.password_change", request, "user", str(user.id))
    db.commit()
    return Response(status_code=204)
