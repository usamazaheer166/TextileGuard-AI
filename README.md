# TextileGuard AI
### Intelligent Fabric Defect Detection, Automated Quality Decision Support & Agentic AI Assistant

TextileGuard AI is a complete, end-to-end computer vision and agentic AI quality inspection platform for the textile manufacturing domain. It combines a leakage-free dataset engineering pipeline, a classical ML baseline (**HOG + Color/Texture + SVM**), modern deep learning object detection (**YOLO11n** exported to **ONNX Runtime**), a configurable **Quality Decision Engine** (`Pass` / `Review` / `Reject`), a **FAISS RAG Knowledge Base**, an **8-tool Agentic AI Assistant (*Textile Style Guide*)**, branded **PDF / CSV / Excel reporting**, and a premium dark-navy industrial **React + TypeScript** SaaS interface.

---

## 1. Problem Statement & Motivation

Manual visual fabric inspection on high-speed looms and knitting lines is labor-intensive, inconsistent under fatigue, and misses fine recurring defects such as clustered needle marks, holes, missing yarns, and oil/dye stains. TextileGuard AI assists quality inspectors by localizing defects in milliseconds, explaining why a sample is routed to **Pass**, **Review**, or **Reject**, preserving an auditable inspection history, and answering operational quality questions via a tool-calling AI assistant grounded in real inspection telemetry and indexed textile knowledge.

---

## 2. Datasets, Sources & Leakage Prevention

Full audit details: [`DATASET_AUDIT.md`](DATASET_AUDIT.md)

| Dataset | Role | License / Source | Size & Format | Integration Decision |
|---|---|---|---|---|
| **FabriD V5** | Primary training, validation & held-out test | **CC BY 4.0** — [Roboflow Universe v10](https://universe.roboflow.com/sabbir-ahmed-rony-s-workspace/febric-defect-detection-and-segm/dataset/10) | 3,166 raw images → **3,131 clean images** (5,185 defect boxes + 788 clean negatives) across 4 classes (`needle_mark`, `hole`, `missing_yarn`, `stain`) | Re-split at the source-stem + perceptual `dHash` cluster level (**2,770 clusters**) into **2,499 train / 316 val / 316 test** eliminating **36 cross-split leaked clusters** found in the raw Roboflow split (**0% leakage verified**). |
| **DME Fabric** | External cross-domain validation benchmark | Supplied archive (`20250129_Fabric_defects.zip`) | 97 webcam images (`1920×1080`), classification folders only (`broken thread`, `damage`, `holes`, `Stain`, `non defective`) | **Not merged** into detection training (no bounding boxes, partially incompatible taxonomy, different camera domain). Evaluated strictly zero-shot. |

---

## 3. System Architecture

Full diagrams & schema: [`ARCHITECTURE.md`](ARCHITECTURE.md)

```mermaid
flowchart LR
    UI["React 18 + TS + Tailwind\n(12 Industrial Pages)"] --> API["FastAPI Modular API\n(/api/v1 + JWT Auth)"]
    API --> ENG["ONNX Runtime / PyTorch\nYOLO11n Engine"]
    API --> DEC["Quality Decision Engine\n(Pass / Review / Reject)"]
    API --> AGENT["Textile Style Guide Agent\n(8 Live Tools + Guardrails)"]
    AGENT --> RAG["FAISS Vector Index\n(TF-IDF + SVD Citations)"]
    AGENT --> LLM["OpenAI / Gemini /\nLocal Grounded Router"]
    API --> DB[("SQLAlchemy + Alembic\nSQLite / PostgreSQL")]
    API --> REP["ReportLab PDF &\nOpenPyXL / CSV Reports"]
```

---

## 4. Machine Learning Research, Baseline Comparison & Results

Full comparison & error analysis: [`reports/evaluation/MODEL_COMPARISON_REPORT.md`](reports/evaluation/MODEL_COMPARISON_REPORT.md)

### Image-Level Comparison (Identical Held-Out FabriD V5 Test Split — 316 Images)

| Model | Bounding-Box Localization | Binary Defective F1 | 5-Class Macro F1 | 5-Class Accuracy | Artifact |
|---|---:|---:|---:|---:|---|
| **Classical Baseline (HOG + HSV/Lab + Texture + RBF SVM)** | No | 79.0% | 39.0% | 39.2% | `models/baseline_hog_svm/hog_svm_baseline.pkl` |
| **YOLO11n — Fresh Local CPU Training (3 epochs @ 320px, 100% leak-free split)** | Yes | 52.1% | 38.3% | 41.8% | `models/yolo11n_trained/best.pt`, `best.onnx` |
| **YOLO11n — 50-Epoch GPU Reference (640px, Active Deployed Model)** | Yes | **86.1%** *(87.6% cal.)* | **78.8%** | **77.5%** *(77.8% cal.)* | `models/active/best.onnx`, `best.pt` |

### Inference Accuracy Optimization Study (Validation-Calibrated, Evaluated Once on Untouched Test Split)

| Inference Strategy | Det Precision | Det Recall | Det F1 (IoU≥0.5) | 5-Class Acc | Binary Defective F1 | Avg CPU Latency |
|---|---:|---:|---:|---:|---:|---:|
| Standard 640px (Uniform `conf=0.21`) | **63.7%** | **58.5%** | **61.0%** | 77.5% | 86.1% | 82.9 ms |
| **Standard 640px + Per-Class Validation Calibration** | 60.5% | **58.5%** | 59.5% | **77.8%** | **87.6%** | **82.9 ms** |
| Ultra-Precision SAHI 2×2 Tiled Fusion *(best for >1920px captures)* | 59.5% | 52.2% | 55.6% | 69.6% | 80.5% | 263.1 ms |

> **Transparency Note**: The active 50-epoch GPU-trained YOLO11n model reports held-out Stage 2 test metrics of **Precision 53.6%**, **Recall 44.5%**, **mAP@0.5 42.4%**, **mAP@0.5:0.95 21.0%** (with `stain` AP50 **61.3%** and `hole` AP50 **57.8%**, vs. tiny `needle_mark` AP50 **24.1%** and thin `missing_yarn` AP50 **26.3%**). On our newly audited clean test split, ONNX Runtime CPU inference averages **70.0 ms/image** (p95 **93.0 ms**), achieving **7.7× speedup** over PyTorch CPU inference (**523.8 ms → 67.7 ms** on the 320px local run) with **0.00000** top-confidence divergence between PyTorch and ONNX. Because the 50-epoch GPU reference was trained on an earlier FabriD V5 split prior to our cluster re-split, we report both its original untouched test metrics and our clean-split evaluation side by side and provide an executable resumable Google Colab GPU notebook ([`ml/notebooks/TextileGuard_YOLO11_Colab_Training.ipynb`](ml/notebooks/TextileGuard_YOLO11_Colab_Training.ipynb)) to re-train `yolo11s` for 80 epochs on our strictly leak-free split.

### External Cross-Domain Benchmark (DME Fabric — 97 Unseen Images)
- **Active YOLO11n**: Precision **87.0%**, Recall **25.0%**, Binary F1 **38.8%** (domain shift & unmapped `broken thread`/`damage` classes reduce zero-shot recall, validating human-in-the-loop review).
- **HOG+SVM Baseline**: Binary F1 **70.8%**.

![Model Comparison Chart](reports/evaluation/model_comparison_chart.png)

---

## 5. Application Screenshots (Verified Running Build)

| Login Portal | Fabric Inspection (Live YOLO11 Bounding Boxes + Decision Engine) |
|---|---|
| ![Login](docs/screenshots/01_login.png) | ![Fabric Inspection](docs/screenshots/02_fabric_inspection.png) |

| Textile Style Guide AI Assistant (Live Tool Calls + RAG Citations) | Overview Dashboard (Live DB Telemetry) |
|---|---|
| ![AI Assistant](docs/screenshots/03_ai_assistant.png) | ![Dashboard](docs/screenshots/04_dashboard.png) |

| Analytics & ML Performance | Midnight Violet High-Level Theme & `Ctrl+K` Command Palette |
|---|---|
| ![Analytics](docs/screenshots/05_analytics.png) | ![Midnight Violet Theme](docs/screenshots/11_theme_midnight_violet.png) |

### Standout UI & Platform Capabilities
- **4 Switchable High-Level Themes**: *Obsidian Cyan*, *Midnight Violet*, *Emerald Foundry*, and *Arctic Pro Light* with instant header switcher.
- **Fabric Vision Studio PRO**: 1-Click Real FabriD V5 Test Samples (*Stain*, *Hole*, *Needle Mark*, *Missing Yarn*, *Clean*), interactive **Before/After Split-Curtain comparison slider**, click-to-highlight bounding boxes, Standard Fast vs. SAHI 2×2 Tiled toggle, and **Live Webcam Capture**.
- **Global Spotlight Command Palette (`Ctrl+K`)**: Jump across all 12 pages or switch themes instantly from the keyboard.

---

## 6. Quick Start on Windows (PowerShell)

### Requirements
- Windows 10/11, Python 3.10–3.12, Node.js 20+

### Option A — Automated Windows Scripts (2 Commands)
```powershell
# 1. First-time setup (venv, dependencies, Alembic migrations, demo accounts, frontend build)
.\scripts\setup_windows.ps1

# 2. Launch FastAPI (http://127.0.0.1:8000) & React UI (http://localhost:5173)
.\scripts\start_windows.ps1
```

### Option B — Manual Local Run
```powershell
# Terminal 1 — FastAPI Backend
cd backend
$env:PYTHONPATH = "$(Resolve-Path ..);$(Resolve-Path .)"
..\.venv\Scripts\python.exe -m alembic upgrade head
..\.venv\Scripts\python.exe -m app.seed --demo-user
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Frontend
cd frontend
npm.cmd run dev
```

### Demo Accounts (Seeded Automatically)
- **Admin**: `admin@textileguard.ai` / `AdminGuard2026!`
- **Inspector**: `inspector@textileguard.ai` / `Inspector2026!`

### Option C — Docker Compose (PostgreSQL + FastAPI + Nginx)
```bash
cp .env.example .env   # set SECRET_KEY and POSTGRES_PASSWORD
docker compose up --build
# Open http://localhost:8080
```

---

## 7. Running ML Pipelines & Automated Tests

```powershell
# 1. Re-run Dataset Audit & Leakage-Free Splits
.\.venv\Scripts\python.exe ml\preprocessing\audit_and_prepare.py

# 2. Re-train Classical ML Baseline (HOG + Color/Texture + SVM)
.\.venv\Scripts\python.exe ml\training\train_hog_svm_baseline.py

# 3. Train YOLO11n Locally & Export ONNX
.\.venv\Scripts\python.exe ml\training\train_yolo11.py --weights ml\training\yolo11n.pt --epochs 3 --imgsz 320 --batch 32

# 4. Run Unified Model Comparison & External DME Benchmark
.\.venv\Scripts\python.exe ml\evaluation\evaluate_and_compare.py

# 5. Standalone CLI Fabric Inference
.\.venv\Scripts\python.exe ml\inference\cli_inspect.py --image data\prepared_fabrid_yolo\images\test\<sample>.jpg --out annotated.jpg

# 6. Automated Backend, Data, Model, RAG & 12-Step E2E Tests
$env:PYTHONPATH = "$PWD;$PWD\backend"
.\.venv\Scripts\python.exe -m pytest -v tests\test_platform.py

# 7. Frontend TypeScript Build & Vitest Suite
cd frontend; npm.cmd run build; npm.cmd test
```

---

## 8. Limitations & Honest Engineering Disclosures

1. **Local Hardware Constraint**: This workstation has an Intel Core i7-1265U CPU with integrated Intel UHD Graphics (no NVIDIA CUDA GPU). Local YOLO11n training was therefore bounded to 3 CPU epochs at 320px (`mAP@0.5 = 8.4%`), proving end-to-end training/export reproducibility while deploying the 50-epoch GPU-trained YOLO11n model (`mAP@0.5 = 42.4%`) for production inference and providing a resumable Google Colab GPU notebook for extended `yolo11s` training.
2. **Small-Object Sensitivity**: In FabriD V5, `needle_mark` boxes have a median area of only **0.015%** of the image; tiny needle marks and thin `missing_yarn` lines remain the highest miss-rate defects at single-scale inference.
3. **LLM Provider Credentials**: No external `OPENAI_API_KEY` or `GEMINI_API_KEY` was supplied in the local environment. Textile Style Guide runs transparently in **Local Grounded Tool-Orchestrator** mode (executing all 8 live tools and FAISS RAG retrieval) and seamlessly upgrades to OpenAI or Gemini when environment credentials are provided in `.env`.
4. **Decision Support Disclaimer**: `Pass` / `Review` / `Reject` recommendations are project-defined configurable rules for operator decision support, not universal textile-industry certifications.
