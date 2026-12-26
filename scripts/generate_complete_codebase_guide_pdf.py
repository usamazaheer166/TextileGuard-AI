"""Generate the Complete TextileGuard AI Codebase, Architecture & Viva Study Guide PDF.

Explains the entire project end-to-end, every single folder and file's purpose,
how to run everything in VS Code, all ML & Agentic AI concepts, and Viva Q&A prep.
Output: docs/TextileGuard_AI_Complete_Project_and_File_Guide.pdf
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = PROJECT_ROOT / "docs" / "TextileGuard_AI_Complete_Project_and_File_Guide.pdf"

NAVY = colors.HexColor("#070D1D")
CYAN = colors.HexColor("#0891B2")
SLATE = colors.HexColor("#475569")
TEXT = colors.HexColor("#1E293B")
LIGHT = colors.HexColor("#F8FAFC")
CALLOUT_BG = colors.HexColor("#ECFEFF")
BORDER = colors.HexColor("#CBD5E1")


def get_styles():
    ss = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle("kicker", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=9.5, textColor=CYAN, spaceAfter=3),
        "title": ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, alignment=0, spaceAfter=6),
        "subtitle": ParagraphStyle("subtitle", parent=ss["Normal"], fontSize=10, leading=14, textColor=SLATE, spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=17, textColor=NAVY, spaceBefore=10, spaceAfter=5),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10.8, leading=14, textColor=CYAN, spaceBefore=8, spaceAfter=3),
        "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.1, leading=13.2, textColor=TEXT, spaceAfter=5),
        "bullet": ParagraphStyle("bullet", parent=ss["BodyText"], fontSize=9.0, leading=12.8, leftIndent=12, firstLineIndent=-8, spaceAfter=3, textColor=TEXT),
        "code": ParagraphStyle("code", parent=ss["Code"], fontName="Courier", fontSize=8.0, leading=11.0, backColor=colors.HexColor("#0F172A"), textColor=colors.HexColor("#E2E8F0"), leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=6),
        "qa_q": ParagraphStyle("qa_q", parent=ss["BodyText"], fontName="Helvetica-Bold", fontSize=9.3, leading=13, textColor=NAVY, spaceBefore=6, spaceAfter=2),
        "qa_a": ParagraphStyle("qa_a", parent=ss["BodyText"], fontSize=9.0, leading=12.8, leftIndent=8, textColor=TEXT, spaceAfter=4),
    }


def make_table(rows: list[list[str]], widths: list[float]):
    ss = getSampleStyleSheet()
    th = ParagraphStyle("th", parent=ss["BodyText"], fontName="Helvetica-Bold", fontSize=7.8, leading=10.2, textColor=colors.white)
    td = ParagraphStyle("td", parent=ss["BodyText"], fontName="Helvetica", fontSize=7.7, leading=10.2, textColor=TEXT)
    td_mono = ParagraphStyle("tdm", parent=ss["BodyText"], fontName="Courier", fontSize=7.4, leading=10.0, textColor=NAVY)
    wrapped = []
    for r_idx, row in enumerate(rows):
        out_row = []
        for c_idx, cell in enumerate(row):
            safe = str(cell).replace("&amp;", "&").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if r_idx == 0:
                out_row.append(Paragraph(safe, th))
            elif c_idx == 0 and ("/" in safe or "." in safe):
                out_row.append(Paragraph(safe, td_mono))
            else:
                out_row.append(Paragraph(safe, td))
        wrapped.append(out_row)
    t = Table(wrapped, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return t


def callout(text: str, st):
    t = Table([[Paragraph(text, st["p"])]], colWidths=[176 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CALLOUT_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3, CYAN),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)
    canvas.drawString(17 * mm, 10 * mm, "TextileGuard AI — Complete Project Understanding, File-by-File Reference & Viva Guide")
    canvas.drawRightString(A4[0] - 17 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf():
    st = get_styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=15 * mm,
        bottomMargin=17 * mm,
        title="TextileGuard AI — Complete Project & File-by-File Study Guide",
    )

    story = [
        # =====================================================================
        # PART 1: BIG PICTURE & END-TO-END FLOW
        # =====================================================================
        Paragraph("COMPLETE PROJECT HANDBOOK · FILE-BY-FILE EXPLANATION · VS CODE GUIDE · VIVA PREP", st["kicker"]),
        Paragraph("TextileGuard AI — Complete Master Study Guide", st["title"]),
        Paragraph(
            "Read this guide from start to finish to understand 100% of your project: how every folder and every single file works, "
            "how data flows from the 4-theme React Pro UI to FastAPI, YOLO11s (800px) ONNX, FAISS RAG, and SQLite/PostgreSQL, how to run it anytime in VS Code, "
            "and how to answer every viva question confidently.",
            st["subtitle"],
        ),
        callout(
            "<b>One-Sentence Summary of Your Project:</b> TextileGuard AI is a full-stack industrial AI web platform that detects 4 fabric defects "
            "(<i>needle_mark, hole, missing_yarn, stain</i>) using a 94-epoch Colab GPU-trained <b>YOLO11s (800px, 0% leakage) ONNX</b> model with validation-calibrated per-class thresholds "
            "(benchmarked against a classical HOG+SVM baseline), computes transparent Pass / Review / Reject quality recommendations, generates PDF &amp; Excel reports, and provides an 8-tool "
            "agentic AI assistant (<i>Textile Style Guide</i>) grounded in a FAISS RAG textile knowledge base.",
            st,
        ),
        Paragraph("1. How the Entire System Works End-to-End (Request Lifecycle)", st["h1"]),
        Paragraph(
            "Understanding these two workflows makes the whole architecture crystal clear:",
            st["p"],
        ),
        Paragraph("<b>Flow A — Fabric Image Inspection (Upload → AI Vision → Decision → Database → PDF):</b>", st["h2"]),
        Paragraph("1. User opens the React frontend (<code>http://localhost:5173</code>) and signs in on <code>LoginPage.tsx</code>. FastAPI verifies the bcrypt password hash in SQLite/PostgreSQL and returns a signed <b>JWT Bearer Token</b>.", st["bullet"]),
        Paragraph("2. User goes to <code>InspectPage.tsx</code>, drops a fabric image, sets confidence/IoU sliders, and clicks <b>Run Defect Inspection</b>. React sends a multipart HTTP <code>POST /api/v1/inspections</code> request with the JWT token.", st["bullet"]),
        Paragraph("3. FastAPI router (<code>backend/app/api/inspections.py</code>) validates file size (≤15 MB) and decodes the image safely via <code>services/images.py</code> (rejecting corrupt/non-image files with HTTP 422).", st["bullet"]),
        Paragraph("4. <code>services/inspections.py</code> calls <code>TextileInferenceEngine</code> (<code>ml/inference/engine.py</code>), which letterboxes the image to 800×800, runs the <b>YOLO11s (800px) ONNX model</b> via ONNX Runtime (~206 ms on CPU, 3.5× faster than PyTorch), applies validation-calibrated per-class thresholds + class-aware NMS (plus optional SAHI 2×2 tiled mode), and returns bounding boxes <code>(x1, y1, x2, y2)</code>, class labels, and confidence scores.", st["bullet"]),
        Paragraph("5. The detections pass immediately into the <b>Quality Decision Engine</b> (<code>ml/inference/decision_engine.py</code>), which computes a weighted severity score and outputs <b>PASS</b>, <b>REVIEW</b>, or <b>REJECT</b> with exact human-readable reasons.", st["bullet"]),
        Paragraph("6. Backend draws high-contrast bounding boxes onto an annotated JPEG + creates a thumbnail, saves all 3 files to local storage, inserts rows into <code>inspections</code>, <code>detections</code>, <code>image_assets</code>, and <code>activity_logs</code>, and returns structured JSON to React.", st["bullet"]),
        Paragraph("7. React renders interactive SVG bounding boxes on top of the zoomable fabric preview, displays the Pass/Review/Reject rationale, lets the inspector manually override the decision or add notes, and lets them download a branded <b>ReportLab PDF</b> or <b>CSV</b>.", st["bullet"]),

        Paragraph("<b>Flow B — Textile Style Guide Agentic AI (Question → Tool Calling → FAISS RAG → Grounded Reply):</b>", st["h2"]),
        Paragraph("1. User asks a question (or attaches an image) on <code>AssistantPage.tsx</code> → sends <code>POST /api/v1/agent/chat</code> or <code>/chat-with-image</code>.", st["bullet"]),
        Paragraph("2. <code>agent/orchestration/orchestrator.py</code> first runs <b>prompt-injection guardrails</b> (blocking attempts like 'ignore previous instructions' or pretending an image was inspected).", st["bullet"]),
        Paragraph("3. The orchestrator plans which of the <b>8 live tools</b> to invoke (e.g., <code>generate_inspection_summary</code> + <code>search_textile_knowledge</code> + <code>get_defect_analytics</code>) and executes them against the REAL database, REAL YOLO11n model, and REAL FAISS vector index.", st["bullet"]),
        Paragraph("4. Retrieved textile documents are cited verbatim as <code>[Source: filename — section]</code>. Every tool trace, citation, and reply is persisted to <code>agent_conversations</code> &amp; <code>agent_messages</code> and displayed in an expandable accordion in the UI.", st["bullet"]),

        # =====================================================================
        # PART 2: HOW TO RUN IN VS CODE LATER
        # =====================================================================
        PageBreak(),
        Paragraph("2. Step-by-Step Guide: How to Run TextileGuard AI Later in VS Code", st["h1"]),
        Paragraph(
            "All dependencies (<code>.venv</code> for Python 3.12 and <code>frontend/node_modules</code> for React) are ALREADY installed inside "
            "your <code>TextileGuard-AI</code> folder! You do not need to reinstall anything unless you move the project to a brand-new PC.",
            st["p"],
        ),
        Paragraph("Step 1 — Open the Project Folder in VS Code", st["h2"]),
        Paragraph("• Open VS Code → Click <b>File → Open Folder...</b> → Select:<br/><code>C:\\Users\\SHUAIB LAPTOP\\Downloads\\Data\\Textile_Gaurd Project\\TextileGuard-AI</code>", st["bullet"]),
        Paragraph("Step 2 — Easiest Way (One-Click PowerShell Script inside VS Code Terminal)", st["h2"]),
        Paragraph("Press <b>Ctrl + `</b> (backtick) in VS Code to open the Integrated Terminal and run:", st["p"]),
        Paragraph(".\\scripts\\start_windows.ps1", st["code"]),
        Paragraph("This automatically seeds demo accounts if missing and launches both the FastAPI backend and the React frontend in two windows!", st["p"]),

        Paragraph("Step 3 — Manual Way in VS Code (2 Split Terminals — Recommended for Viva Live Demo)", st["h2"]),
        Paragraph("Open Terminal 1 (Backend API — Port 8000) and paste these 3 lines:", st["p"]),
        Paragraph(
            "cd backend<br/>"
            "$env:PYTHONPATH = \"$(Resolve-Path ..);$(Resolve-Path .)\"<br/>"
            "..\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000",
            st["code"],
        ),
        Paragraph("Click the <b>+</b> (or Split Terminal) icon in VS Code to open Terminal 2 (React Frontend — Port 5173) and paste:", st["p"]),
        Paragraph(
            "$env:PATH = \"$env:LOCALAPPDATA\\Programs\\nodejs;$env:PATH\"<br/>"
            "cd frontend<br/>"
            "npm.cmd run dev",
            st["code"],
        ),
        Paragraph("<i>Important Windows tip:</i> Always use <b><code>npm.cmd</code></b> instead of <code>npm</code> in Windows PowerShell because Windows execution policy blocks <code>npm.ps1</code> by default.", st["p"]),

        Paragraph("Step 4 — Open the Live App & Demo Login Accounts", st["h2"]),
        make_table(
            [
                ["Resource", "URL / Credentials"],
                ["Web Application (React UI)", "http://localhost:5173"],
                ["FastAPI Interactive Swagger Docs", "http://127.0.0.1:8000/docs"],
                ["Health & Readiness Check", "http://127.0.0.1:8000/health/ready"],
                ["Admin Demo Login", "admin@textileguard.ai  /  AdminGuard2026!  (or click 'Fill Admin Demo')"],
                ["Inspector Demo Login", "inspector@textileguard.ai  /  Inspector2026!  (or click 'Fill Inspector Demo')"],
            ],
            [56 * mm, 120 * mm],
        ),
        Spacer(1, 5),
        Paragraph("Step 5 — How to Stop the Servers Cleanly", st["h2"]),
        Paragraph("Click inside each VS Code terminal and press <b>Ctrl + C</b>. Both servers shut down immediately.", st["p"]),
        Paragraph("Step 6 — How to Run Automated Tests or CLI Inference in VS Code", st["h2"]),
        Paragraph(
            "# Run full backend + data + ONNX + RAG + 12-step E2E pytest suite:<br/>"
            "$env:PYTHONPATH = \"$PWD;$PWD\\backend\"<br/>"
            ".\\.venv\\Scripts\\python.exe -m pytest -v tests\\test_platform.py<br/><br/>"
            "# Run frontend TypeScript check + Vitest suite:<br/>"
            "cd frontend; $env:PATH = \"$env:LOCALAPPDATA\\Programs\\nodejs;$env:PATH\"; npm.cmd test",
            st["code"],
        ),
        Paragraph("Step 7 — Optional: Connect a Real OpenAI or Gemini API Key Later", st["h2"]),
        Paragraph(
            "Copy <code>.env.example</code> to <code>.env</code> in the <code>TextileGuard-AI/</code> root and set either "
            "<code>OPENAI_API_KEY=sk-...</code> or <code>GEMINI_API_KEY=AIza...</code>, then restart the FastAPI backend. "
            "Without a key, Textile Style Guide runs cleanly in <b>Local Grounded Tool-Orchestrator</b> mode using all 8 live tools + FAISS RAG.",
            st["p"],
        ),

        # =====================================================================
        # PART 3: MACHINE LEARNING CONCEPTS EXPLAINED SIMPLY
        # =====================================================================
        PageBreak(),
        Paragraph("3. Core Machine Learning & AI Concepts Used in This Project", st["h1"]),
        Paragraph("<b>1. Why Data Leakage Happened in FabriD V5 &amp; How We Fixed It:</b>", st["h2"]),
        Paragraph(
            "In the raw Roboflow ZIP, multiple photos of the SAME fabric piece (e.g., <code>F001_clean_Far2</code> and <code>F001_clean_close2</code>) "
            "or near-identical camera burst frames landed in BOTH training and test folders (36 leaked clusters + 35 exact perceptual duplicates). "
            "If a model sees almost the same fabric in train and test, its test accuracy is artificially inflated. We solved this using "
            "<b>Union-Find clustering</b> across filename source stems, MD5 hashes, and perceptual <code>dHash</code> (Hamming ≤ 3), keeping every "
            "related group inside ONE split (2,499 train / 316 val / 316 test = <b>0% cross-split leakage</b>).",
            st["p"],
        ),
        Paragraph("<b>2. Why We Did NOT Merge DME Fabric Into Training:</b>", st["h2"]),
        Paragraph(
            "DME Fabric only has 97 webcam photos in 5 folder names (<i>broken thread, damage, holes, Stain, non defective</i>) with NO bounding boxes. "
            "You cannot train an object detector without boxes, and inventing fake boxes is bad science. Instead, we used DME Fabric as an "
            "<b>external cross-domain zero-shot test</b>, proving domain shift exists (YOLO precision 87.0%, recall 25.0%).",
            st["p"],
        ),
        Paragraph("<b>3. Classical ML Baseline (HOG + Color + Texture + RBF SVM) vs. Active YOLO11s (800px, 0% Leak):</b>", st["h2"]),
        Paragraph(
            "Universities require comparing a modern deep learning model against a classical ML baseline. Our baseline extracts 1,878 handcrafted "
            "features per image (Histogram of Oriented Gradients + HSV/Lab color histograms + Laplacian/Sobel edge energy) and trains an RBF SVM "
            "(tuned on validation split only → best <code>C=2.0</code>). On the untouched 0%-leakage test split, HOG+SVM achieves <b>79.0% binary F1</b> but only "
            "<b>39.0% 5-class Macro F1</b> and <b>cannot draw bounding boxes</b>. Our Colab GPU-trained <b>YOLO11s (800px, 94 epochs)</b> localizes multiple "
            "defects simultaneously, achieves <b>97.1% binary precision</b>, <b>81.9% binary F1</b>, and <b>70.0% 5-class Macro F1</b> (+31.0 points over HOG+SVM), "
            "and nearly doubled micro-defect <i>needle_mark</i> AP@0.5 from 24.1% to <b>46.8%</b>.",
            st["p"],
        ),
        Paragraph("<b>4. Multi-Hardware Training Strategy (Local CPU Verification + Colab T4 GPU Production Model):</b>", st["h2"]),
        Paragraph(
            "Your laptop has an Intel Core i7-1265U CPU with integrated Intel UHD graphics (no NVIDIA CUDA GPU). We ran a local CPU YOLO11n "
            "verification run (3 epochs @ 320px, <code>models/yolo11n_trained/</code>, 7.7× ONNX CPU speedup) AND trained our production <b>YOLO11s @ 800px</b> "
            "model for <b>94 epochs on Google Colab Tesla T4 GPU</b> (<code>ml/notebooks/TextileGuard_YOLO11_Colab_Training.ipynb</code>) strictly on the 100% leak-free split, "
            "then exported &amp; deployed <code>best.pt</code> + <code>best.onnx</code> + <code>per_class_thresholds.json</code> into <code>models/active/</code>.",
            st["p"],
        ),
        Paragraph("<b>5. Key Detection Metrics You Should Know for Viva:</b>", st["h2"]),
        make_table(
            [
                ["Metric", "Plain-English Meaning"],
                ["IoU (Intersection over Union)", "Overlap area between predicted box and ground-truth box divided by their union. IoU ≥ 0.50 counts as a True Positive (TP)."],
                ["Precision", "Of all defects the model predicted, what % were real? High precision = fewer false alarms (TP / (TP + FP))."],
                ["Recall", "Of all real defects on the fabric, what % did the model catch? High recall = fewer missed defects (TP / (TP + FN))."],
                ["F1-Score", "Harmonic mean of Precision & Recall: 2×P×R / (P+R). Balances false alarms vs. missed defects."],
                ["mAP@0.5", "Mean Average Precision across all 4 classes at IoU ≥ 0.50 (area under each class's Precision-Recall curve)."],
                ["mAP@0.5:0.95", "Strict COCO metric averaging mAP across 10 IoU thresholds from 0.50 to 0.95 (measures box tightness)."],
                ["ONNX Runtime", "Cross-platform optimized neural network inference engine. Runs our exported YOLO11n ~7.7× faster on CPU without needing PyTorch loaded."],
            ],
            [40 * mm, 136 * mm],
        ),

        # =====================================================================
        # PART 4: COMPLETE FILE-BY-FILE DICTIONARY
        # =====================================================================
        PageBreak(),
        Paragraph("4. Complete File-by-File Explanation (Every Folder &amp; Every File)", st["h1"]),
        Paragraph("4.1 Root Configuration &amp; Documentation Files", st["h2"]),
        make_table(
            [
                ["File Path", "What This File Does"],
                [".env.example", "Template listing all environment variables (DATABASE_URL, SECRET_KEY, MODEL_DIR, OPENAI_API_KEY, GEMINI_API_KEY, demo credentials). No real secrets are committed."],
                [".gitignore", "Tells Git to ignore .venv, node_modules, SQLite .db files, prepared dataset images, and caches before pushing to GitHub."],
                ["requirements.txt", "Pinned Python package dependencies for FastAPI, SQLAlchemy, Alembic, PyTorch/Ultralytics, ONNX Runtime, scikit-learn, FAISS, pypdf, ReportLab, OpenPyXL, and pytest."],
                ["docker-compose.yml", "Defines the 3-container production stack: PostgreSQL 16 database + FastAPI backend + Nginx-hosted React frontend."],
                ["README.md", "Main GitHub homepage documentation: problem, datasets, Mermaid architecture diagram, benchmark results, embedded UI screenshots, setup steps, and honest limitations."],
                ["PROJECT_PLAN.md", "Phase-by-phase engineering plan documenting hardware specs and deliverable milestones."],
                ["ARCHITECTURE.md", "System architecture Mermaid flowchart, 14-table database ER diagram, and security/ML design decisions."],
                ["DATASET_AUDIT.md", "Full audit report for FabriD V5 and DME Fabric: counts, leakage clusters eliminated, bbox area statistics, and non-merge justification."],
                ["REQUIREMENTS_TRACEABILITY.md", "Maps every requirement from ML Semester Project.pdf directly to the files that satisfy it."],
                ["PROJECT_STATUS.md", "Live completion ledger clearly distinguishing completed items from hardware/API-key constraints."],
            ],
            [56 * mm, 120 * mm],
        ),

        Paragraph("4.2 Machine Learning Pipeline (`ml/` &amp; `models/`)", st["h2"]),
        make_table(
            [
                ["File Path", "What This File Does"],
                ["ml/preprocessing/audit_and_prepare.py", "Reads both raw datasets non-destructively, checks corrupted images, converts 5,218 polygons to YOLO bboxes, runs MD5 + dHash + source-stem Union-Find clustering to eliminate leakage, writes 80/10/10 YOLO dataset, split_manifest.csv, JSON audits, and plots."],
                ["ml/training/train_hog_svm_baseline.py", "Extracts 1,878 HOG + HSV/Lab color + Laplacian/Sobel texture features per image, tunes RBF & Linear SVMs on validation split only, evaluates best model on untouched test split, saves .pkl artifact + confusion matrix."],
                ["ml/training/train_yolo11.py", "Runs YOLO11n transfer learning with textile-safe augmentations, calibrates confidence threshold on validation F1 curve, evaluates held-out test split, exports dynamic ONNX (opset 17), and verifies PyTorch vs ONNX parity."],
                ["ml/evaluation/evaluate_and_compare.py", "Benchmarks HOG+SVM, Local CPU YOLO11n, and 50-epoch GPU YOLO11n on the identical test split, computes small-object (<1% area) error analysis, runs external 97-image DME Fabric zero-shot validation, promotes best model to models/active/, and writes comparison chart & report."],
                ["ml/evaluation/validation_tuning_study.py", "Validation-only hyperparameter sweep across 8 confidence thresholds (0.10–0.60) and two input resolutions (480px vs 640px) to justify operating threshold & latency trade-off."],
                ["ml/evaluation/verify_onnx_parity.py", "Standalone verification script proving best.pt and best.onnx return identical detections (0.00000 confidence diff) on real test images."],
                ["ml/inference/engine.py", "Reusable inference engine (OnnxDetector, UltralyticsDetector, TextileInferenceEngine, draw_detections) shared by FastAPI, CLI, and the AI Agent. Handles letterboxing, class-aware NMS, timing, and SHA-256 tracking."],
                ["ml/inference/decision_engine.py", "Transparent Quality Decision Engine: computes weighted severity scores and outputs PASS / REVIEW / REJECT with exact rule explanations and uncertainty flags."],
                ["ml/inference/cli_inspect.py", "Command-line tool to inspect a single image or folder of images from terminal, returning JSON and optional annotated JPEG."],
                ["ml/notebooks/TextileGuard_YOLO11_Colab_Training.ipynb", "Executable, resumable Google Colab T4/A100 GPU notebook with Google Drive checkpoint saving every 5 epochs for extended 80-epoch yolo11s training + ONNX export."],
                ["ml/evaluation/integrate_colab_yolo11s.py &amp; promote_colab_model.py", "Evaluates the 94-epoch Colab GPU YOLO11s (800px) checkpoint on val/test/DME, calibrates per-class thresholds on val only, exports training curves, and promotes weights + thresholds into models/active/."],
                ["models/active/*", "Production deployed detector — 94-epoch Colab GPU YOLO11s @ 800px (best.onnx 36 MB, best.pt 18.3 MB, class_names.json, model_metrics.json, per_class_thresholds.json, results.csv)."],
                ["models/yolo11n_trained/*", "Freshly trained local CPU YOLO11n artifacts (best.pt, best.onnx, results.csv, args.yaml, metrics)."],
                ["models/baseline_hog_svm/*", "Trained classical ML baseline (hog_svm_baseline.pkl, metrics.json)."],
                ["models/stage2_reference/*", "Preserved backup copy of the 50-epoch GPU reference checkpoint and Stage 2 metrics."],
            ],
            [62 * mm, 114 * mm],
        ),

        # =====================================================================
        # PART 4.3: AGENT & KNOWLEDGE BASE
        # =====================================================================
        Spacer(1, 6),
        Paragraph("4.3 Agentic AI &amp; FAISS RAG System (`agent/` &amp; `knowledge_base/`)", st["h2"]),
        make_table(
            [
                ["File Path", "What This File Does"],
                ["agent/orchestration/orchestrator.py", "Core brain of 'Textile Style Guide'. Checks user prompt for prompt-injection attacks, plans which of the 8 real tools to invoke, blocks hallucinated inspections when no image is attached, executes tools, records traces & citations, and formats grounded responses."],
                ["agent/tools/registry.py", "Defines metadata & descriptions for all 8 registered tools (inspect_fabric_image, inspect_batch, get_inspection_history, get_defect_analytics, generate_inspection_summary, search_textile_knowledge, get_model_information, generate_report)."],
                ["agent/rag/vector_store.py", "FAISS RAG engine (TextileKnowledgeRAG). Extracts text from PDF (pypdf), TXT, and Markdown, sanitizes prompt-injection payloads inside documents, performs overlapping section-aware chunking, creates TF-IDF + TruncatedSVD normalized vectors, builds FAISS IndexFlatIP, and runs hybrid vector + lexical search."],
                ["agent/providers/llm.py", "Configurable LLM adapter supporting OpenAI Chat Completions, Google Gemini API, and transparent Local Grounded Tool-Orchestrator mode when no external API key is configured."],
                ["knowledge_base/documents/fabric_defect_taxonomy.md", "Curated domain guide describing visual appearance, manufacturing causes, detection challenges, and corrective actions for needle_mark, hole, missing_yarn, and stain."],
                ["knowledge_base/documents/quality_decision_policy.md", "Documents the configurable Pass / Review / Reject severity rules, uncertainty bands, manual override workflow, and confidence score interpretation."],
                ["knowledge_base/documents/model_limitations_and_imaging.md", "Documents FabriD V5 & DME Fabric lineage, small-object recall limits, domain shift, and camera/lighting best practices for operators."],
                ["knowledge_base/index/*", "Persisted FAISS binary vector index (faiss.index), fitted TF-IDF/SVD embedder (embedder.pkl), and chunk metadata (chunks.json)."],
            ],
            [64 * mm, 112 * mm],
        ),

        Paragraph("4.4 FastAPI Backend, Database &amp; Migrations (`backend/`)", st["h2"]),
        make_table(
            [
                ["File Path", "What This File Does"],
                ["backend/app/main.py", "FastAPI application factory & lifespan manager: initializes DB engine, loads YOLO11n ONNX model once at startup, registers ModelVersion SHA-256, loads FAISS RAG index, syncs knowledge docs, configures CORS & security headers, starts hourly draft-purge task, and mounts all 8 routers."],
                ["backend/app/seed.py", "CLI seeder (`python -m app.seed --demo-user`) that creates roles (admin, user) and default demo accounts if they do not already exist."],
                ["backend/app/core/config.py", "Pydantic Settings class reading all config from .env (database URL, JWT secret, CORS origins, upload limits, model directory, LLM provider keys)."],
                ["backend/app/core/security.py", "Security utilities: bcrypt password hashing/verification, password strength checks, JWT HS256 token creation & decoding, UTC timestamp helpers."],
                ["backend/app/db/base.py &amp; session.py", "SQLAlchemy 2.0 DeclarativeBase, engine initialization (with SQLite PRAGMA foreign_keys=ON), and FastAPI `get_db()` dependency generator."],
                ["backend/app/models/entities.py", "Defines all 14 database tables: Role, User, RevokedToken, ModelVersion, BatchJob, Inspection, ImageAsset, Detection, Report, AgentConversation, AgentMessage, KnowledgeDocument, SystemSetting, ActivityLog."],
                ["backend/app/schemas/__init__.py", "Pydantic v2 request/response validation schemas ensuring strict typing for auth, detections, quality decisions, batches, agent chat, knowledge docs, and settings."],
                ["backend/app/api/deps.py", "Reusable FastAPI dependencies: JWT Bearer extraction, revocation check, `get_current_user`, `require_admin`, `get_inference`, and owner/admin inspection authorization."],
                ["backend/app/api/auth.py", "Auth endpoints: /register, /login (with 5-attempt 15-min lockout), /logout (server-side token revocation), /me profile update, and /change-password."],
                ["backend/app/api/inspections.py", "Single inspection upload, multi-image BatchJob creation, batch Excel (.xlsx) & CSV exports, paginated filtered history, PATCH notes & manual Pass/Review/Reject overrides, DELETE, owner-only image streaming, and PDF/CSV single reports."],
                ["backend/app/api/agent.py", "Wires all 8 real Python tools to live DB/inference/RAG/reporting services for the authenticated user, exposes /agent/info, /conversations, /chat, and /chat-with-image."],
                ["backend/app/api/knowledge.py", "Upload/delete/list PDF/TXT/MD knowledge documents, sync DB with FAISS index, and live /knowledge/search endpoint."],
                ["backend/app/api/reports.py", "User analytics summary (/reports/summary), filtered history CSV, executive summary PDF, and report audit log."],
                ["backend/app/api/settings.py", "GET/PUT /settings/decision-rules to live-configure Quality Decision Engine thresholds in the database."],
                ["backend/app/api/admin.py", "Admin-only endpoints: platform stats, user CRUD/disable/role changes, global inspections view, activity audit log, and global CSV exports."],
                ["backend/app/api/system.py", "Public /health, /health/ready (checks DB + model + RAG), and /api/v1/model (serves active model metrics, comparison JSON, and dataset audit JSON to the frontend)."],
                ["backend/app/services/*.py", "Business logic layer: `inference.py` (concurrency semaphore wrapper), `inspections.py` (full inspect pipeline & query filters), `images.py` (strict image validation & thumbnailing), `storage.py` (path-traversal-safe local storage), `reporting.py` (ReportLab PDF + formula-safe CSV + OpenPyXL Excel), `stats.py` (SQL aggregations), `activity.py` (audit logging)."],
                ["backend/alembic/* &amp; alembic.ini", "Alembic schema migration framework (`0001_initial_schema.py`) so database tables upgrade cleanly on SQLite or PostgreSQL."],
            ],
            [62 * mm, 114 * mm],
        ),

        # =====================================================================
        # PART 4.5: FRONTEND, DOCKER, SCRIPTS, TESTS, REPORTS
        # =====================================================================
        Spacer(1, 6),
        Paragraph("4.5 Premium React + TypeScript Frontend (`frontend/`)", st["h2"]),
        make_table(
            [
                ["File Path", "What This File Does"],
                ["frontend/package.json &amp; vite.config.ts", "Lists React 18, TypeScript, Tailwind CSS, Framer Motion, Recharts, Lucide icons, TanStack Query, Vitest; proxies `/api` and `/health` to FastAPI port 8000 in dev."],
                ["frontend/tailwind.config.js &amp; src/index.css", "Defines the custom deep-navy (#040814/#070D1D), charcoal glass panels, electric-cyan accents, atmospheric grid background, and reusable button/input classes."],
                ["frontend/src/App.tsx &amp; main.tsx", "Root React mount, QueryClientProvider, AuthProvider, ProtectedRoute guards (regular & adminOnly), and React Router routes for all 12 pages."],
                ["frontend/src/api/client.ts &amp; types.ts", "Typed Fetch API client automatically attaching Bearer JWT tokens, handling file downloads & authenticated image blobs, plus TypeScript interfaces matching FastAPI schemas."],
                ["frontend/src/lib/auth.tsx", "React AuthContext managing login, registration, logout, session restore via `/auth/me`, and current user state."],
                ["frontend/src/components/Layout.tsx &amp; ui.tsx", "Responsive dark-navy sidebar + mobile drawer + top telemetry bar (`Layout.tsx`) and shared UI primitives (`StatCard`, `DecisionBadge`, `DefectBadge`, `AuthedImage`, `EmptyState`)."],
                ["frontend/src/pages/LoginPage.tsx", "Page 1 — Split-screen Sign In / Register portal with quick Admin & Inspector demo buttons."],
                ["frontend/src/pages/DashboardPage.tsx", "Page 2 — Overview Dashboard with live KPI cards, AreaChart activity trend, Pass/Review/Reject PieChart, defect BarChart, and recent inspections."],
                ["frontend/src/lib/theme.tsx &amp; components/CommandPalette.tsx", "4 switchable industrial SaaS themes (Obsidian Cyan, Midnight Violet, Emerald Foundry, Arctic Pro) persisted to localStorage + Ctrl+K global Command Palette."],
                ["frontend/src/pages/InspectPage.tsx", "Page 3 — Fabric Studio PRO: 1-Click Real Sample Gallery, drag-and-drop canvas, Before/After Split-Curtain comparison slider, click-to-highlight boxes, SAHI 2×2 toggle, Live Webcam capture, zoom 50%–300%, Decision Engine rationale, override, PDF/CSV export &amp; AI Explain."],
                ["frontend/src/pages/BatchPage.tsx", "Page 4 — Multi-image upload queue (up to 25 images), progress bar, summary KPIs, isolated failure list, per-image table, Excel (.xlsx) & CSV exports, and past batches."],
                ["frontend/src/pages/HistoryPage.tsx", "Page 5 — Searchable, filterable (defect class, decision) paginated inspection history with authenticated thumbnails, quick AI Explain, PDF download, and delete."],
                ["frontend/src/pages/AnalyticsPage.tsx", "Page 6 — Live operational defect analytics combined with held-out per-class metrics, HOG+SVM vs YOLO11 comparison chart, error analysis, and external DME benchmark."],
                ["frontend/src/pages/AssistantPage.tsx", "Page 7 — Textile Style Guide AI chat: saved sessions sidebar, direct image attachment for live inspection, formatted Markdown replies, expandable live tool traces, and FAISS RAG citation pills."],
                ["frontend/src/pages/ReportsPage.tsx", "Page 8 — One-click Executive Summary PDF & History CSV generators plus generated reports audit log."],
                ["frontend/src/pages/ModelInfoPage.tsx", "Page 9 — Active ONNX detector specs, SHA-256 digest, held-out test metrics, FabriD V5 leakage-free split summary, DME Fabric policy, and limitations."],
                ["frontend/src/pages/KnowledgeBasePage.tsx", "Page 10 — Upload PDF/TXT/MD SOPs, view indexed chunk counts & injection guard status, delete docs, and test live FAISS similarity search."],
                ["frontend/src/pages/SettingsPage.tsx", "Page 11 — Edit & persist Quality Decision Engine thresholds plus inspector profile and password change."],
                ["frontend/src/pages/UsersPage.tsx", "Page 12 — Admin-only User Provisioning, enable/disable accounts, search directory, and Platform Activity Audit Log tab."],
                ["frontend/src/test/app.test.tsx &amp; setup.ts", "Vitest + React Testing Library automated frontend unit tests."],
            ],
            [62 * mm, 114 * mm],
        ),

        Paragraph("4.6 Deployment, Automation, Tests &amp; Reports (`docker/`, `scripts/`, `tests/`, `reports/`, `docs/`)", st["h2"]),
        make_table(
            [
                ["File Path", "What This File Does"],
                ["docker/backend.Dockerfile, frontend.Dockerfile, nginx.conf", "Production container definitions: Python 3.12 backend with Alembic+seed startup, multi-stage Node 22 → Nginx 1.27 SPA reverse proxy."],
                ["scripts/setup_windows.ps1 &amp; start_windows.ps1", "Automated Windows PowerShell scripts for one-time environment setup and daily 1-command local startup."],
                ["scripts/generate_university_pdfs.py &amp; generate_complete_codebase_guide_pdf.py", "ReportLab PDF generators producing the 1-page Proposal, 8-page Semester Report, and this Complete Project & File Guide PDF directly from live JSON/charts."],
                ["tests/test_platform.py", "Comprehensive pytest suite testing dataset 0% leakage, ONNX engine, Decision Engine, FAISS RAG & injection guard, and the complete 12-step End-to-End API workflow (5/5 passed)."],
                ["reports/dataset_audit/* &amp; reports/evaluation/*", "Machine-readable JSON audits, model comparison JSON/MD, validation tuning experiments, error analysis JSON, and dark-theme visual plots."],
                ["docs/API.md, COLAB_TRAINING_GUIDE.md, screenshots/*, *.pdf", "Complete API reference, Colab GPU runbook, 10 verified live application screenshots, and submission PDFs."],
            ],
            [62 * mm, 114 * mm],
        ),

        # =====================================================================
        # PART 5: VIVA PREPARATION Q&A
        # =====================================================================
        PageBreak(),
        Paragraph("5. Top 12 Viva Examination Questions &amp; Winning Answers", st["h1"]),
        Paragraph("Practice these exact questions before your final viva — every answer is backed by verified facts from your codebase:", st["p"]),

        Paragraph("Q1: Why did you choose Fabric Defect Detection instead of standard classification topics?", st["qa_q"]),
        Paragraph("A: Standard topics (disease detection, sentiment analysis, MNIST, etc.) are overused and disallowed. Industrial textile defect detection is a high-value real-world manufacturing vision problem requiring multi-object localization of tiny defects (like 0.015%-area needle marks) plus decision-support explainability.", st["qa_a"]),

        Paragraph("Q2: What data problem did you discover during your dataset audit?", st["qa_q"]),
        Paragraph("A: Two critical findings: (1) The raw FabriD V5 Roboflow split had 36 leaked source/perceptual clusters across train/val/test plus 35 exact perceptual duplicates. We eliminated leakage completely using Union-Find clustering on source stems + MD5 + perceptual dHash (0% overlap verified by pytest). (2) DME Fabric had only 97 classification-only images with no bounding boxes, so we refused to merge it and used it strictly for zero-shot external validation.", st["qa_a"]),

        Paragraph("Q3: Why did you build a HOG + SVM baseline and how does your active YOLO11s (800px) compare?", st["qa_q"]),
        Paragraph("A: To scientifically prove deep learning adds value over classical computer vision on the exact same 0%-leakage held-out test split. HOG+Color+Texture+RBF SVM achieved 79.0% binary F1 but only 39.0% 5-class Macro F1 and cannot localize bounding boxes. Our 94-epoch Colab GPU YOLO11s (800px) provides multi-defect spatial bounding boxes, jumps to 70.0% 5-class Macro F1 (+31.0 points), 97.1% binary precision, 81.9% binary F1, and 46.8% needle_mark AP@0.5.", st["qa_a"]),

        Paragraph("Q4: Why did you convert polygon labels to bounding boxes, and what augmentations did you use?", st["qa_q"]),
        Paragraph("A: FabriD V5 contained 5,218 polygon annotations and 2 box annotations. Converting polygons to tight axis-aligned normalized boxes enabled fast YOLO11n object detection. We used textile-safe augmentations (horizontal/vertical flips valid for isotropic fabrics, ±8° rotation, mild HSV jitter, scale 0.35, and closing mosaic in final epochs to keep tiny defects sharp).", st["qa_a"]),

        Paragraph("Q5: Why is ONNX Runtime used in the FastAPI backend instead of loading PyTorch directly?", st["qa_q"]),
        Paragraph("A: Exporting `best.pt` to dynamic-shape `best.onnx` (opset 17) reduced CPU inference latency by 3.5× on 800px YOLO11s (728.1 ms → 206.3 ms) and 7.7× on 320px YOLO11n (523.8 ms → 67.7 ms) with 0.00000 top-confidence difference vs. PyTorch, and avoids heavy PyTorch/CUDA dependencies in production containers.", st["qa_a"]),

        Paragraph("Q6: Which defect class is hardest for the model and how did you improve micro-defect detection?", st["qa_q"]),
        Paragraph("A: `needle_mark` (median area 0.015%) and `missing_yarn` (thin, low-contrast threads). Upgrading from 640px YOLO11n to 800px YOLO11s (94 epochs on Colab T4 GPU) nearly doubled `needle_mark` AP@0.5 from 24.1% to 46.8% (61.2% precision), and validation-calibrated per-class thresholds dropped the small-box miss rate from 74.5% to 55.0%. We also added SAHI 2×2 tiled inference for ultra-tiny defects.", st["qa_a"]),

        Paragraph("Q7: How did you tune the confidence threshold without overfitting the test set?", st["qa_q"]),
        Paragraph("A: Strictly on the 316-image validation split — first via uniform threshold/resolution sweeps (`validation_tuning_study.py`), and then via per-class F1 calibration (`needle_mark: 0.14, hole: 0.14, missing_yarn: 0.18, stain: 0.30`) which boosted untouched test Binary F1 from 66.9% to 81.9% and 5-Class Macro F1 from 58.7% to 70.0% without ever tuning on the test split.", st["qa_a"]),

        Paragraph("Q8: How is your Agentic AI ('Textile Style Guide') different from a simple LLM chatbot wrapper?", st["qa_q"]),
        Paragraph("A: The trained YOLO11n model is one of 8 real executable tools inside an agent orchestrator (`agent/orchestration/orchestrator.py`). Depending on the user's request, the agent decides which tools to call (live image inspection, batch summary, DB history, SQL defect analytics, PDF report generation, model info, or FAISS RAG search), executes them on real data, logs every tool trace transparently in the UI, and refuses to pretend it inspected an image if no inference tool ran.", st["qa_a"]),

        Paragraph("Q9: How does your RAG Knowledge Base work and how do you prevent prompt injection?", st["qa_q"]),
        Paragraph("A: Uploaded PDF/TXT/MD documents are extracted, scrubbed by regex prompt-injection filters (redacting phrases like 'ignore previous instructions'), chunked with section headers, embedded via TF-IDF + TruncatedSVD L2-normalized vectors, and indexed in FAISS (`IndexFlatIP`). Queries run hybrid vector + lexical re-ranking and attach exact `[Source: filename — section]` citations.", st["qa_a"]),

        Paragraph("Q10: How does the Quality Decision Engine work — is it an industry standard?", st["qa_q"]),
        Paragraph("A: No — we explicitly disclaim it is a project-defined configurable decision-support engine, not an ISO/ASTM certification. It maps detections to PASS, REVIEW, or REJECT using configurable severity weights (e.g., high-confidence hole ≥ 0.45 triggers REJECT; borderline scores trigger REVIEW), explains every triggered rule, and supports audited human manual overrides.", st["qa_a"]),

        Paragraph("Q11: What security measures are implemented in your backend?", st["qa_q"]),
        Paragraph("A: Bcrypt password hashing, HS256 JWT tokens with a server-side `revoked_tokens` table (real logout), 5-attempt 15-minute account lockout, strict image decoding/pixel-count validation, path-traversal-safe storage, owner/admin-scoped image endpoints, CSV formula-injection neutralization, and prompt-injection guardrails.", st["qa_a"]),

        Paragraph("Q12: How did you test the complete system end-to-end?", st["qa_q"]),
        Paragraph("A: Three layers: (1) Automated pytest (`5/5 passed`) verifying 0% data leakage, ONNX engine, Decision Engine, FAISS RAG/injection guard, and a full 12-step E2E workflow from login through YOLO inference, manual override, batch `.xlsx`, agent tool calling, and PDF generation; (2) Vitest + TypeScript strict build on React; (3) Live browser verification across 10 screens with real fabric images.", st["qa_a"]),
    ]

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Generated Complete Study & Viva Guide PDF: {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
