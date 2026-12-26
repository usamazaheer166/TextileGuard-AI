"""Initial schema for TextileGuard AI v2.0 platform.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op
from app.db.base import Base
from app import models  # noqa: F401

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
