"""TextileGuard AI — Tool Registry for Textile Style Guide Agent (8 Real Tools).

Every tool executes against live system services (real YOLO11 inference engine,
real SQLAlchemy database, real FAISS RAG index, real PDF report generator).
The agent never fabricates inspection outputs or citations.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]


TOOL_SPECS_METADATA = [
    {
        "name": "inspect_fabric_image",
        "description": "Run the live trained fabric defect detector on an uploaded or referenced image and return bounding boxes, classes, confidences, and quality decision.",
    },
    {
        "name": "inspect_batch",
        "description": "Inspect multiple fabric images or summarize a batch processing job with defect breakdown and failed items.",
    },
    {
        "name": "get_inspection_history",
        "description": "Retrieve recent saved fabric inspections for the current user, including detection counts, defect types, and Pass/Review/Reject recommendations.",
    },
    {
        "name": "get_defect_analytics",
        "description": "Compute real defect frequency distributions, class-wise mean confidences, daily trends, and Pass/Review/Reject breakdowns from the database.",
    },
    {
        "name": "generate_inspection_summary",
        "description": "Generate a structured technical breakdown of a specific inspection ID (or latest inspection) explaining every detected defect, severity score, and decision rule.",
    },
    {
        "name": "search_textile_knowledge",
        "description": "Search the FAISS RAG textile knowledge base for defect causes, visual characteristics, quality policies, and imaging best practices with source citations.",
    },
    {
        "name": "get_model_information",
        "description": "Return active model architecture, training dataset, held-out test metrics (mAP50, precision, recall, per-class AP), baseline comparison, and known limitations.",
    },
    {
        "name": "generate_report",
        "description": "Generate an official downloadable PDF/CSV inspection or summary report and return its download URL and metadata.",
    },
]
