from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select

from app.core.security import hash_password
from app.db.base import Base
from app.db.session import SessionLocal, get_engine, init_engine
from app.main import ensure_roles
from app.models import Role, User


def seed(demo_user: bool = False):
    init_engine()
    Base.metadata.create_all(get_engine())
    with SessionLocal() as db:
        ensure_roles(db)
        admin_role = db.scalar(select(Role).where(Role.name == "admin"))
        user_role = db.scalar(select(Role).where(Role.name == "user"))

        admin_email = (os.getenv("ADMIN_EMAIL") or "admin@textileguard.ai").lower()
        admin_pw = os.getenv("ADMIN_PASSWORD") or "AdminGuard2026!"
        if not db.scalar(select(User.id).where(User.email == admin_email)):
            db.add(User(email=admin_email, full_name="Platform Administrator", password_hash=hash_password(admin_pw), role_id=admin_role.id))
            print(f"[SEED] Created admin account: {admin_email} / {admin_pw}")
        else:
            print(f"[SEED] Admin account already exists: {admin_email}")

        if demo_user:
            demo_email = (os.getenv("DEMO_EMAIL") or "inspector@textileguard.ai").lower()
            demo_pw = os.getenv("DEMO_PASSWORD") or "Inspector2026!"
            if not db.scalar(select(User.id).where(User.email == demo_email)):
                db.add(User(email=demo_email, full_name="Senior QA Inspector", password_hash=hash_password(demo_pw), role_id=user_role.id))
                print(f"[SEED] Created demo inspector account: {demo_email} / {demo_pw}")
            else:
                print(f"[SEED] Demo account already exists: {demo_email}")
        db.commit()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo-user", action="store_true")
    args = p.parse_args()
    seed(demo_user=args.demo_user)
