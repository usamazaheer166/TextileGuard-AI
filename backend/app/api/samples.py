from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/samples", tags=["samples"])
SAMPLES_DIR = Path(__file__).resolve().parents[2] / "demo_samples"


@router.get("")
def list_demo_samples():
    manifest_p = SAMPLES_DIR / "manifest.json"
    if not manifest_p.is_file():
        return []
    items = json.loads(manifest_p.read_text(encoding="utf-8"))
    for it in items:
        it["url"] = f"/api/v1/samples/{it['id']}"
    return items


@router.get("/{sample_id}")
def get_demo_sample(sample_id: str):
    manifest_p = SAMPLES_DIR / "manifest.json"
    if not manifest_p.is_file():
        raise HTTPException(404, "Demo samples not configured.")
    items = json.loads(manifest_p.read_text(encoding="utf-8"))
    match = next((x for x in items if x["id"] == sample_id), None)
    if not match:
        raise HTTPException(404, "Sample not found.")
    file_path = SAMPLES_DIR / match["filename"]
    if not file_path.is_file():
        raise HTTPException(404, "Sample file missing.")
    return FileResponse(str(file_path), media_type="image/jpeg", filename=match["filename"])
