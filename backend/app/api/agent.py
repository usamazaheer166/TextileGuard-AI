from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from agent import LLMProvider, TextileStyleGuideAgent
from agent.tools.registry import TOOL_SPECS_METADATA

from ..core.config import get_settings
from ..core.security import utcnow
from ..db.session import get_db
from ..models import AgentConversation, AgentMessage, BatchJob, Inspection, Report, User
from ..schemas import AgentChatIn, AgentConversationOut, AgentMessageOut
from ..services import stats as stats_svc
from ..services.activity import log_activity
from ..services.images import ImageError, load_image
from ..services.inspections import run_inspection, to_out
from ..services.storage import get_storage
from .deps import get_current_user

router = APIRouter(prefix="/agent", tags=["agent"])


def _build_agent_for_user(request: Request, db: Session, user: User) -> TextileStyleGuideAgent:
    """Bind all 8 real agent tools to live backend services for this authenticated user."""
    s = get_settings()
    svc = getattr(request.app.state, "inference", None)
    rag = getattr(request.app.state, "rag", None)
    storage = get_storage()

    def tool_inspect_fabric_image(image_path: str | None = None, raw_bytes: bytes | None = None, filename: str = "fabric.jpg") -> dict[str, Any]:
        if svc is None:
            return {"error": "Vision model is not loaded.", "_summary": "Vision model unavailable."}
        if raw_bytes is None:
            if not image_path:
                return {"error": "No image provided.", "_summary": "No image provided."}
            from pathlib import Path
            p = Path(image_path)
            raw_bytes = p.read_bytes()
            filename = p.name
        img = load_image(raw_bytes, s.max_image_pixels)
        insp = run_inspection(
            db, user, filename, raw_bytes, img, None, None, svc, storage,
            getattr(request.app.state, "model_version_id", None), auto_save=True,
        )
        out = to_out(insp)
        return {
            "inspection_id": str(insp.id),
            "filename": insp.original_filename,
            "status": insp.status,
            "detection_count": insp.detection_count,
            "inference_ms": insp.inference_ms,
            "confidence_threshold": insp.confidence_threshold,
            "class_counts": out.class_counts,
            "detections": [d.model_dump(mode="json") for d in out.detections],
            "decision": out.decision.model_dump(mode="json"),
            "_summary": f"Inspected '{insp.original_filename}': {insp.detection_count} defect(s), recommendation={out.decision.recommendation.upper()}.",
        }

    def tool_inspect_batch(batch_id: str | None = None) -> dict[str, Any]:
        batch = None
        if batch_id:
            try:
                batch = db.get(BatchJob, uuid.UUID(batch_id))
            except Exception:
                batch = None
        if batch is None:
            batch = db.scalar(select(BatchJob).where(BatchJob.user_id == user.id).order_by(BatchJob.created_at.desc()).limit(1))
        if batch is None or (batch.user_id != user.id and user.role.name != "admin"):
            return {"found": False, "message": "No batch inspection jobs found yet.", "_summary": "No batch jobs found."}
        return {
            "found": True,
            "batch_id": str(batch.id),
            "name": batch.name,
            "status": batch.status,
            "total_files": batch.total_files,
            "succeeded_files": batch.succeeded_files,
            "failed_files": batch.failed_files,
            "total_defects": batch.total_defects,
            "decisions": batch.decision_counts or {},
            "failures": batch.failures or [],
            "_summary": f"Loaded batch '{batch.name}': {batch.succeeded_files}/{batch.total_files} succeeded, {batch.total_defects} defects.",
        }

    def tool_get_inspection_history(limit: int = 10) -> dict[str, Any]:
        q = select(Inspection).where(Inspection.user_id == user.id, Inspection.is_saved.is_(True)).order_by(Inspection.created_at.desc()).limit(limit)
        rows = db.scalars(q).unique().all()
        items = [
            {
                "id": str(r.id),
                "filename": r.original_filename,
                "created_at": r.created_at.isoformat(),
                "detection_count": r.detection_count,
                "recommendation": r.decision_override or r.decision_recommendation,
                "classes": list({d.class_name for d in r.detections}),
            }
            for r in rows
        ]
        return {"total": len(items), "items": items, "_summary": f"Retrieved {len(items)} recent inspection(s)."}

    def tool_get_defect_analytics() -> dict[str, Any]:
        data = stats_svc.summary(db, user_id=None if user.role.name == "admin" else user.id)
        data["_summary"] = f"Analytics computed: {data['inspections']} saved inspections, {data['defects_detected']} total defects."
        return data

    def tool_generate_inspection_summary(inspection_id: str | None = None) -> dict[str, Any]:
        insp = None
        if inspection_id:
            try:
                insp = db.get(Inspection, uuid.UUID(inspection_id))
            except Exception:
                insp = None
        if insp is None:
            insp = db.scalar(select(Inspection).where(Inspection.user_id == user.id).order_by(Inspection.created_at.desc()).limit(1))
        if insp is None or (insp.user_id != user.id and user.role.name != "admin"):
            return {"found": False, "message": "No inspections found yet. Upload an image first.", "_summary": "No inspection found."}
        out = to_out(insp)
        return {
            "found": True,
            "inspection_id": str(insp.id),
            "filename": insp.original_filename,
            "status": insp.status,
            "created_at": insp.created_at.isoformat(),
            "detection_count": insp.detection_count,
            "confidence_threshold": insp.confidence_threshold,
            "inference_ms": insp.inference_ms,
            "class_counts": out.class_counts,
            "detections": [d.model_dump(mode="json") for d in out.detections],
            "decision": out.decision.model_dump(mode="json"),
            "manual_override": insp.decision_override,
            "_summary": f"Summarized inspection {str(insp.id)[:8]} ({insp.original_filename}): {insp.detection_count} defect(s).",
        }

    def tool_search_textile_knowledge(query: str, top_k: int = 4) -> dict[str, Any]:
        if rag is None:
            return {"hits": [], "_summary": "Knowledge base not initialized."}
        hits = [h.to_dict() for h in rag.search(query, top_k=top_k)]
        return {"query": query, "hits": hits, "_summary": f"Retrieved {len(hits)} cited knowledge chunk(s) from FAISS index."}

    def tool_get_model_information() -> dict[str, Any]:
        info = dict(getattr(request.app.state, "model_info", None) or {})
        info["_summary"] = f"Loaded metadata for active model {info.get('name', 'unknown')} ({info.get('backend', 'n/a')})."
        return info

    def tool_generate_report(inspection_id: str | None = None, format: str = "pdf") -> dict[str, Any]:
        insp = None
        if inspection_id:
            try:
                insp = db.get(Inspection, uuid.UUID(inspection_id))
            except Exception:
                insp = None
        if insp is None:
            insp = db.scalar(select(Inspection).where(Inspection.user_id == user.id).order_by(Inspection.created_at.desc()).limit(1))
        if insp is not None and (insp.user_id == user.id or user.role.name == "admin"):
            db.add(Report(user_id=user.id, inspection_id=insp.id, report_type="inspection", file_format=format, row_count=len(insp.detections)))
            db.commit()
            return {
                "generated": True,
                "report_type": "inspection",
                "format": format,
                "inspection_id": str(insp.id),
                "download_url": f"/api/v1/inspections/{insp.id}/report.{format}",
                "row_count": len(insp.detections),
                "_summary": f"Prepared {format.upper()} report for inspection {str(insp.id)[:8]}.",
            }
        return {
            "generated": True,
            "report_type": "summary",
            "format": "pdf",
            "download_url": "/api/v1/reports/summary.pdf",
            "row_count": 0,
            "_summary": "Prepared account summary PDF report link.",
        }

    tools = {
        "inspect_fabric_image": tool_inspect_fabric_image,
        "inspect_batch": tool_inspect_batch,
        "get_inspection_history": tool_get_inspection_history,
        "get_defect_analytics": tool_get_defect_analytics,
        "generate_inspection_summary": tool_generate_inspection_summary,
        "search_textile_knowledge": tool_search_textile_knowledge,
        "get_model_information": tool_get_model_information,
        "generate_report": tool_generate_report,
    }
    provider = LLMProvider(
        provider=s.llm_provider,
        openai_api_key=s.openai_api_key,
        openai_model=s.openai_model,
        gemini_api_key=s.gemini_api_key,
        gemini_model=s.gemini_model,
    )
    return TextileStyleGuideAgent(tools=tools, llm_provider=provider)


def _conv_out(c: AgentConversation) -> AgentConversationOut:
    return AgentConversationOut(
        id=c.id,
        title=c.title,
        created_at=c.created_at,
        updated_at=c.updated_at,
        messages=[
            AgentMessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                tool_calls=m.tool_calls or [],
                citations=m.citations or [],
                provider_info=m.provider_info,
                inspection_id=m.inspection_id,
                created_at=m.created_at,
            )
            for m in c.messages
        ],
    )


@router.get("/info")
def agent_info(request: Request):
    s = get_settings()
    provider = LLMProvider(
        provider=s.llm_provider,
        openai_api_key=s.openai_api_key,
        openai_model=s.openai_model,
        gemini_api_key=s.gemini_api_key,
        gemini_model=s.gemini_model,
    )
    rag = getattr(request.app.state, "rag", None)
    return {
        "name": "Textile Style Guide — Intelligent Fabric Quality Assistant",
        "provider": provider.status().__dict__,
        "tools": TOOL_SPECS_METADATA,
        "knowledge_chunks_indexed": len(rag.chunks) if rag else 0,
    }


@router.get("/conversations", response_model=list[AgentConversationOut])
def list_conversations(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(AgentConversation).where(AgentConversation.user_id == user.id).order_by(AgentConversation.updated_at.desc()).limit(30)).unique().all()
    return [_conv_out(c) for c in rows]


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conv = db.get(AgentConversation, conversation_id)
    if not conv or (conv.user_id != user.id and user.role.name != "admin"):
        raise HTTPException(404, "Conversation not found.")
    db.delete(conv)
    db.commit()


@router.post("/chat")
def chat_text(body: AgentChatIn, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _execute_chat(
        request=request,
        db=db,
        user=user,
        message=body.message,
        conversation_id=body.conversation_id,
        inspection_id=str(body.inspection_id) if body.inspection_id else None,
        batch_id=str(body.batch_id) if body.batch_id else None,
        uploaded_file=None,
    )


@router.post("/chat-with-image")
def chat_with_image(
    request: Request,
    message: str = Form("Inspect this fabric image and explain any detected defects."),
    conversation_id: str | None = Form(None),
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    cid = uuid.UUID(conversation_id) if conversation_id else None
    return _execute_chat(
        request=request,
        db=db,
        user=user,
        message=message,
        conversation_id=cid,
        inspection_id=None,
        batch_id=None,
        uploaded_file=file,
    )


def _execute_chat(
    request: Request,
    db: Session,
    user: User,
    message: str,
    conversation_id: uuid.UUID | None,
    inspection_id: str | None,
    batch_id: str | None,
    uploaded_file: UploadFile | None,
):
    conv = db.get(AgentConversation, conversation_id) if conversation_id else None
    if conv is None or conv.user_id != user.id:
        conv = AgentConversation(id=uuid.uuid4(), user_id=user.id, title=message.strip()[:72] or "Quality Session")
        db.add(conv)
        db.flush()

    tmp_path = None
    if uploaded_file is not None:
        raw = uploaded_file.file.read(get_settings().max_upload_bytes + 1)
        if len(raw) > get_settings().max_upload_bytes:
            raise HTTPException(413, "Image exceeds maximum upload size.")
        try:
            load_image(raw, get_settings().max_image_pixels)
        except ImageError as e:
            raise HTTPException(422, str(e))
        storage = get_storage()
        key = f"agent_uploads/{user.id}/{uuid.uuid4().hex}_{uploaded_file.filename or 'fabric.jpg'}"
        storage.put(key, raw)
        tmp_path = str(storage.path_of(key))

    user_msg = AgentMessage(
        conversation_id=conv.id,
        role="user",
        content=message,
        inspection_id=uuid.UUID(inspection_id) if inspection_id else None,
    )
    db.add(user_msg)
    db.flush()

    agent = _build_agent_for_user(request, db, user)
    result = agent.run(
        message=message,
        inspection_id=inspection_id,
        batch_id=batch_id,
        uploaded_image_path=tmp_path,
    )

    # Extract newly created inspection_id if inspect_fabric_image ran
    linked_insp_id = uuid.UUID(inspection_id) if inspection_id else None
    for tc in result.get("tool_calls", []):
        if tc.get("tool") == "inspect_fabric_image" and tc.get("output", {}).get("inspection_id"):
            linked_insp_id = uuid.UUID(tc["output"]["inspection_id"])

    import json as _json
    safe_tool_calls = _json.loads(_json.dumps(result.get("tool_calls", []), default=str))
    safe_citations = _json.loads(_json.dumps(result.get("citations", []), default=str))
    safe_provider = _json.loads(_json.dumps(result.get("provider"), default=str))

    assistant_msg = AgentMessage(
        conversation_id=conv.id,
        role="assistant",
        content=result["reply"],
        tool_calls=safe_tool_calls,
        citations=safe_citations,
        provider_info=safe_provider,
        inspection_id=linked_insp_id,
    )
    conv.updated_at = utcnow()
    db.add(assistant_msg)
    log_activity(db, user, "agent.chat", request, "conversation", str(conv.id), {"tools": [t["tool"] for t in result.get("tool_calls", [])]})
    db.commit()
    db.refresh(conv)
    db.refresh(assistant_msg)

    return {
        "conversation_id": str(conv.id),
        "message": AgentMessageOut(
            id=assistant_msg.id,
            role=assistant_msg.role,
            content=assistant_msg.content,
            tool_calls=assistant_msg.tool_calls or [],
            citations=assistant_msg.citations or [],
            provider_info=assistant_msg.provider_info,
            inspection_id=assistant_msg.inspection_id,
            created_at=assistant_msg.created_at,
        ),
        "guardrail_triggered": result.get("guardrail_triggered", False),
    }
