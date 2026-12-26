# TextileGuard AI — Master Engineering Execution Plan

## Hardware & Environment Profile
- **OS**: Windows 11 (x64)
- **CPU**: 12th Gen Intel Core i7-1265U (10 cores / 12 logical threads)
- **RAM**: 31.69 GB
- **GPU**: Intel UHD Graphics (integrated; no NVIDIA CUDA GPU present locally)
- **Disk**: >420 GB free
- **Runtimes**: Python 3.12.10 (isolated `.venv`), Node.js v22.14.0 / npm 10.9.2

## Phased Execution Strategy

| Phase | Scope | Key Outputs |
|---|---|---|
| **Phase 0: Audit & Architecture** | Inspect FabriD V5 ZIP, DME Fabric ZIP, existing TextileGuard ZIP, University PDF, and system hardware. | `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `DATASET_AUDIT.md`, `REQUIREMENTS_TRACEABILITY.md`, `PROJECT_STATUS.md` |
| **Phase 1: Dataset Engineering** | Validate images & annotations, convert polygons to normalized bboxes, detect exact MD5 & perceptual dHash duplicates, cluster related fabric source stems, rebuild leakage-free 80/10/10 FabriD V5 splits, audit DME Fabric as external validation only. | `ml/preprocessing/audit_and_prepare.py`, `data/prepared_fabrid_yolo/`, `reports/dataset_audit/*` |
| **Phase 2: Classical ML Baseline** | Implement HOG + HSV/Lab Color + Laplacian Texture + RBF/Linear SVM tuned on validation split; evaluate on identical held-out FabriD V5 test split and external DME Fabric benchmark. | `ml/training/train_hog_svm_baseline.py`, `models/baseline_hog_svm/*` |
| **Phase 3: Modern Deep Learning (YOLO11)** | Train YOLO11n locally via transfer learning on leakage-free FabriD V5 with textile-safe augmentations; calibrate operating threshold on validation F1 curve; evaluate on untouched held-out test split; export ONNX & verify PyTorch/ONNX parity; provide resumable Colab T4/A100 GPU notebook for extended YOLO11s/m runs; compare all models objectively. | `ml/training/train_yolo11.py`, `ml/evaluation/evaluate_and_compare.py`, `ml/notebooks/TextileGuard_YOLO11_Colab_Training.ipynb`, `models/yolo11n_trained/*`, `models/active/*`, `reports/evaluation/*` |
| **Phase 4: Inference & Decision Engine** | Build reusable ONNX/PyTorch inference engine + transparent Pass/Review/Reject Quality Decision Engine with configurable severity thresholds and manual override audit trail. | `ml/inference/engine.py`, `ml/inference/decision_engine.py` |
| **Phase 5: Agentic AI & FAISS RAG** | Build **Textile Style Guide** orchestrator with 8 real live tools, FAISS + TF-IDF/SVD vector store (PDF/TXT/MD ingestion, chunking, citations), configurable OpenAI/Gemini + transparent local grounded tool-router providers, and prompt-injection guardrails. | `agent/rag/vector_store.py`, `agent/tools/registry.py`, `agent/providers/llm.py`, `agent/orchestration/orchestrator.py`, `knowledge_base/documents/*` |
| **Phase 6: Modular FastAPI Backend** | Upgrade FastAPI backend with SQLAlchemy 2.0 + Alembic migrations, JWT auth + token revocation + account lockout, BatchJob tracking, Decision Rules settings, Knowledge Base API, Agent API, PDF/CSV/XLSX reporting, and Admin audit logs. | `backend/app/*`, `backend/alembic/*` |
| **Phase 7: Premium React Frontend** | Build industrial dark-navy & cyan SaaS UI from scratch with React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, Recharts, and Lucide icons across all 12 required pages. | `frontend/src/*` |
| **Phase 8: Testing, Live Verification & Delivery** | Execute pytest (data, model, ONNX, RAG, API, 12-step E2E workflow), Vitest frontend tests, live browser verification + screenshots, Docker & Windows scripts, comprehensive README, and final integrated ZIP. | `tests/test_platform.py`, `docs/screenshots/*`, `docker-compose.yml`, `scripts/*`, `TextileGuard-AI-Complete.zip` |
