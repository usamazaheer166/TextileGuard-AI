from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.rag.vector_store import extract_text_from_file, sanitize_document_text

from ..core.config import get_settings
from ..db.session import get_db
from ..models import KnowledgeDocument, User
from ..schemas import KnowledgeDocOut
from ..services.activity import log_activity
from .deps import get_current_user

router = APIRouter(prefix="/knowledge", tags=["knowledge"])
ALLOWED_EXTS = {".pdf", ".txt", ".md", ".markdown"}


def _safe_doc_name(name: str) -> str:
    base = (name or "document.md").replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return base[:160]


def sync_knowledge_db(db: Session, rag) -> None:
    """Ensure pre-seeded files in knowledge_base/documents are registered in DB."""
    if rag is None:
        return
    docs_dir = Path(rag.docs_dir)
    existing = {d.filename: d for d in db.scalars(select(KnowledgeDocument)).all()}
    chunk_counts: dict[str, int] = {}
    for c in rag.chunks:
        chunk_counts[c["source"]] = chunk_counts.get(c["source"], 0) + 1

    for path in sorted(docs_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTS:
            continue
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if path.name not in existing:
            db.add(
                KnowledgeDocument(
                    id=uuid.uuid4(),
                    filename=path.name,
                    title=path.stem.replace("_", " ").replace("-", " ").title(),
                    content_type="application/pdf" if path.suffix.lower() == ".pdf" else "text/markdown",
                    size_bytes=len(raw),
                    sha256=sha,
                    chunk_count=chunk_counts.get(path.name, 0),
                    redactions_count=0,
                )
            )
        else:
            existing[path.name].chunk_count = chunk_counts.get(path.name, 0)
    db.commit()


@router.get("/documents", response_model=list[KnowledgeDocOut])
def list_documents(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rag = getattr(request.app.state, "rag", None)
    sync_knowledge_db(db, rag)
    rows = db.scalars(select(KnowledgeDocument).order_by(KnowledgeDocument.created_at.desc())).all()
    return [
        KnowledgeDocOut(
            id=d.id,
            filename=d.filename,
            title=d.title,
            content_type=d.content_type,
            size_bytes=d.size_bytes,
            chunk_count=d.chunk_count,
            redactions_count=d.redactions_count,
            created_at=d.created_at,
        )
        for d in rows
    ]


@router.post("/documents", response_model=KnowledgeDocOut, status_code=201)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        raise HTTPException(503, "RAG index is not available.")

    safe_name = _safe_doc_name(file.filename or "guide.txt")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(422, f"Unsupported document type '{ext}'. Allowed: .pdf, .txt, .md")

    raw = file.file.read(get_settings().max_upload_bytes + 1)
    if not raw or len(raw) > get_settings().max_upload_bytes:
        raise HTTPException(413, "Document is empty or exceeds maximum allowed size.")

    dst = Path(rag.docs_dir) / safe_name
    dst.write_bytes(raw)
    try:
        extracted = extract_text_from_file(dst)
    except Exception as e:
        dst.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not extract text from document: {e}")

    _, redactions = sanitize_document_text(extracted)
    rag.rebuild_index()
    chunks_for_doc = sum(1 for c in rag.chunks if c["source"] == safe_name)

    existing = db.scalar(select(KnowledgeDocument).where(KnowledgeDocument.filename == safe_name))
    sha = hashlib.sha256(raw).hexdigest()
    if existing:
        existing.title = (title or existing.title).strip()
        existing.size_bytes = len(raw)
        existing.sha256 = sha
        existing.chunk_count = chunks_for_doc
        existing.redactions_count = redactions
        doc = existing
    else:
        doc = KnowledgeDocument(
            id=uuid.uuid4(),
            filename=safe_name,
            title=(title or Path(safe_name).stem.replace("_", " ").title()).strip(),
            content_type=file.content_type or "text/plain",
            size_bytes=len(raw),
            sha256=sha,
            chunk_count=chunks_for_doc,
            redactions_count=redactions,
            uploaded_by_id=user.id,
        )
        db.add(doc)

    log_activity(db, user, "knowledge.upload", request, "knowledge_document", str(doc.id), {"filename": safe_name, "chunks": chunks_for_doc, "redactions": redactions})
    db.commit()
    db.refresh(doc)
    return KnowledgeDocOut(
        id=doc.id,
        filename=doc.filename,
        title=doc.title,
        content_type=doc.content_type,
        size_bytes=doc.size_bytes,
        chunk_count=doc.chunk_count,
        redactions_count=doc.redactions_count,
        created_at=doc.created_at,
    )


@router.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: uuid.UUID, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = db.get(KnowledgeDocument, doc_id)
    if not doc:
        raise HTTPException(404, "Knowledge document not found.")
    rag = getattr(request.app.state, "rag", None)
    if rag:
        (Path(rag.docs_dir) / doc.filename).unlink(missing_ok=True)
    db.delete(doc)
    log_activity(db, user, "knowledge.delete", request, "knowledge_document", str(doc_id), {"filename": doc.filename})
    db.commit()
    if rag:
        rag.rebuild_index()


@router.get("/search")
def search_knowledge(
    request: Request,
    q: str = Query(..., min_length=2, max_length=400),
    top_k: int = Query(5, ge=1, le=12),
    user: User = Depends(get_current_user),
):
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        return {"query": q, "hits": []}
    return {"query": q, "hits": [h.to_dict() for h in rag.search(q, top_k=top_k)]}
