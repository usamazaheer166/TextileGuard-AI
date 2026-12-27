"""TextileGuard AI — Tool Registry & Gemini Native Function Declarations (8 Real Tools).

Every tool executes against live system services (real YOLO11s 800px ONNX inference
engine, real SQLAlchemy database, real FAISS RAG index, real PDF report generator).
The agent never fabricates inspection outputs or citations.
"""
from __future__ import annotations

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
        "description": "Run the live trained YOLO11s (800px) fabric defect detector on an uploaded image and return bounding boxes, classes, confidences, and quality decision.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "image_path": {
                    "type": "STRING",
                    "description": "Server path of the uploaded fabric image (supplied automatically when the user attaches an image).",
                }
            },
        },
    },
    {
        "name": "inspect_batch",
        "description": "Retrieve and summarize a multi-image batch processing job including total images, succeeded/failed counts, defect totals, and Pass/Review/Reject counts.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "batch_id": {
                    "type": "STRING",
                    "description": "Optional UUID of a specific batch job. Omit to inspect the user's most recent batch job.",
                }
            },
        },
    },
    {
        "name": "get_inspection_history",
        "description": "Retrieve recent saved fabric inspections for the authenticated user, including filenames, timestamps, defect counts, classes, and Pass/Review/Reject decisions.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "limit": {
                    "type": "INTEGER",
                    "description": "Number of recent inspections to retrieve (1 to 30, default 10).",
                }
            },
        },
    },
    {
        "name": "get_defect_analytics",
        "description": "Compute live defect frequency distributions, class-wise mean confidences, daily inspection trends, average latency, and Pass/Review/Reject breakdowns from the database.",
        "parameters": {
            "type": "OBJECT",
            "properties": {},
        },
    },
    {
        "name": "generate_inspection_summary",
        "description": "Generate a structured technical breakdown of a specific inspection ID (or the user's latest inspection) explaining every detected defect, bounding box, severity score, and decision rationale.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "inspection_id": {
                    "type": "STRING",
                    "description": "Optional UUID of the inspection to summarize. Omit to summarize the most recent inspection.",
                }
            },
        },
    },
    {
        "name": "search_textile_knowledge",
        "description": "Search the FAISS RAG textile quality knowledge base for defect root causes, visual characteristics, Pass/Review/Reject policy rules, corrective loom/knitting actions, and camera/imaging guidance with exact source citations.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "Focused search query describing the textile defect, quality policy, or root-cause question.",
                },
                "top_k": {
                    "type": "INTEGER",
                    "description": "Number of top RAG chunks to retrieve (1 to 6, default 4).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_model_information",
        "description": "Return active vision model metadata including architecture (YOLO11s 800px ONNX), training dataset (FabriD V5), held-out test metrics (mAP@0.5, precision, recall, per-class AP), HOG+SVM baseline comparison, and known limitations.",
        "parameters": {
            "type": "OBJECT",
            "properties": {},
        },
    },
    {
        "name": "generate_report",
        "description": "Generate an official downloadable PDF or CSV inspection/summary report and return its authenticated download URL and row count.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "inspection_id": {
                    "type": "STRING",
                    "description": "Optional UUID of the inspection to report on. Omit to generate a report for the latest inspection.",
                },
                "format": {
                    "type": "STRING",
                    "description": "Report format: 'pdf' (default) or 'csv'.",
                },
            },
        },
    },
]


def get_gemini_function_declarations(exclude: set[str] | None = None) -> list[dict[str, Any]]:
    """Build Gemini-compatible `functionDeclarations` list from registered tools."""
    skip = exclude or set()
    decls: list[dict[str, Any]] = []
    for spec in TOOL_SPECS_METADATA:
        if spec["name"] in skip:
            continue
        entry: dict[str, Any] = {
            "name": spec["name"],
            "description": spec["description"],
        }
        params = spec.get("parameters")
        if params and params.get("properties"):
            entry["parameters"] = params
        decls.append(entry)
    return decls
