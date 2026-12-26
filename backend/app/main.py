from __future__ import annotations

import asyncio
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import delete, select

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.rag.vector_store import TextileKnowledgeRAG  # noqa: E402

from .api import admin, agent, auth, inspections, knowledge, reports, samples, settings as settings_api, system  # noqa: E402
from .core.config import Settings, get_settings  # noqa: E402
from .core.security import utcnow  # noqa: E402
from .db.base import Base  # noqa: E402
from .db.session import SessionLocal, get_engine, init_engine  # noqa: E402
from .models import ModelVersion, RevokedToken, Role  # noqa: E402
from .services.inference import load_inference_service  # noqa: E402
from .services.inspections import purge_drafts  # noqa: E402
from .services.storage import get_storage  # noqa: E402

log = logging.getLogger("textileguard")


def ensure_roles(db):
    for name in ("admin", "user"):
        if not db.scalar(select(Role.id).where(Role.name == name)):
            db.add(Role(name=name))
    db.commit()


def register_model_version(db, svc) -> uuid.UUID | None:
    if svc is None:
        return None
    i = svc.info
    mv = db.scalar(select(ModelVersion).where(ModelVersion.sha256 == i["sha256"]))
    if mv is None:
        mv = ModelVersion(
            name=i["name"],
            version=str(i["version"]),
            backend=i["backend"],
            file_name=i["file_name"],
            sha256=i["sha256"],
            classes=i["classes"],
            input_size=i["input_size"],
            default_confidence=svc.default_conf,
            metrics={k: i.get(k) for k in ("validation_metrics", "test_metrics", "per_class_test", "source")},
        )
        db.add(mv)
    for other in db.scalars(select(ModelVersion).where(ModelVersion.is_active.is_(True), ModelVersion.sha256 != i["sha256"])):
        other.is_active = False
    mv.is_active = True
    db.commit()
    return mv.id


async def _purge_loop(app: FastAPI):
    s: Settings = app.state.settings
    while True:
        await asyncio.sleep(3600)
        try:
            def work():
                with SessionLocal() as db:
                    n = purge_drafts(db, get_storage(), s.draft_ttl_hours)
                    db.execute(delete(RevokedToken).where(RevokedToken.expires_at < utcnow()))
                    db.commit()
                    return n
            await asyncio.to_thread(work)
        except Exception:
            log.exception("Periodic maintenance failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.settings = s
    logging.basicConfig(level=s.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    init_engine()
    if s.app_env != "production" and s.database_url.startswith("sqlite"):
        Base.metadata.create_all(get_engine())
    app.state.inference = load_inference_service(s)
    app.state.model_info = app.state.inference.info if app.state.inference else None
    app.state.rag = TextileKnowledgeRAG(Path(s.knowledge_docs_dir), Path(s.knowledge_index_dir))
    with SessionLocal() as db:
        ensure_roles(db)
        app.state.model_version_id = register_model_version(db, app.state.inference)
        knowledge.sync_knowledge_db(db, app.state.rag)
        purge_drafts(db, get_storage(), s.draft_ttl_hours)
    task = asyncio.create_task(_purge_loop(app))
    log.info(
        "TextileGuard AI API started (env=%s, model=%s, rag_chunks=%d)",
        s.app_env,
        "loaded" if app.state.inference else "not_loaded",
        len(app.state.rag.chunks),
    )
    yield
    task.cancel()


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title="TextileGuard AI Platform API",
        version="2.0.0",
        lifespan=lifespan,
        description="Intelligent Fabric Defect Detection, Automated Quality Decision Support & Textile Style Guide Agentic AI Platform.",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Content-Disposition", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("Unhandled error rid=%s %s %s", rid, request.method, request.url.path)
            response = JSONResponse(status_code=500, content={"detail": "Internal server error.", "request_id": rid})
        response.headers.update({"X-Request-ID": rid, "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"})
        if request.url.path not in ("/health", "/health/ready"):
            log.info("%s %s -> %s %.0fms rid=%s", request.method, request.url.path, response.status_code, (time.perf_counter() - t0) * 1000, rid)
        return response

    app.include_router(system.router)
    for r in (auth.router, inspections.router, samples.router, reports.router, agent.router, knowledge.router, settings_api.router, admin.router):
        app.include_router(r, prefix="/api/v1")
    return app


app = create_app()
