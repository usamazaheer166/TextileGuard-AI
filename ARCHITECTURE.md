# TextileGuard AI — System Architecture

## High-Level Platform Architecture

```mermaid
flowchart TB
    subgraph UI["Premium React + TypeScript Frontend (Vite / Tailwind / Recharts / Framer Motion)"]
        P1["Overview Dashboard"]
        P2["Fabric Inspection Canvas\n(Zoom, SVG Boxes, Override)"]
        P3["Batch Processing\n(Multi-Upload, Excel/CSV)"]
        P4["Textile Style Guide\nAgentic Chat + Tool Traces"]
        P5["Analytics, Reports, Model Info,\nKnowledge Base, Settings, Admin"]
    end

    subgraph API["FastAPI Modular Backend (/api/v1)"]
        AUTH["JWT Auth + Bcrypt\n+ Revocation + Lockout"]
        INSP["Inspection & Batch\nOrchestration"]
        DEC["Configurable Quality\nDecision Engine\n(Pass / Review / Reject)"]
        REP["ReportLab PDF &\nOpenPyXL / CSV Exporter"]
        KBAPI["Knowledge Base\nIngestion API"]
        AGAPI["Agent Orchestration\nEndpoint"]
    end

    subgraph ML["Computer Vision & ML Layer"]
        ENG["TextileInferenceEngine\n(ONNX Runtime / PyTorch)"]
        MOD["Active Model\n(YOLO11n ONNX + SHA-256)"]
        BASE["Classical Baseline\n(HOG + Color/Texture + SVM)"]
    end

    subgraph AGENT["Textile Style Guide Agentic System"]
        ORCH["Orchestrator + Guardrails\n(8 Real Tools)"]
        PROV["LLM Providers\n(OpenAI / Gemini / Local Grounded)"]
        RAG["FAISS Vector Index\n(TF-IDF + SVD Embeddings)"]
    end

    subgraph DATA["Persistence Layer"]
        DB[("SQLAlchemy 2.0 + Alembic\nSQLite (Local) / PostgreSQL (Docker)")]
        FS[("Local Object Storage\nOriginal / Annotated / Thumbnails")]
        KBF[("Knowledge Base Docs\nPDF / TXT / Markdown")]
    end

    UI -->|HTTPS / REST + Bearer JWT| API
    INSP --> ENG --> MOD
    INSP --> DEC
    INSP --> DB
    INSP --> FS
    REP --> DB
    AGAPI --> ORCH
    ORCH --> PROV
    ORCH --> RAG
    ORCH -->|Live Tools| INSP
    ORCH -->|Live Tools| DB
    ORCH -->|Live Tools| REP
    KBAPI --> RAG
    RAG --> KBF
```

## Database Entity-Relationship Design

```mermaid
erDiagram
    ROLES ||--o{ USERS : assigns
    USERS ||--o{ INSPECTIONS : owns
    USERS ||--o{ BATCH_JOBS : creates
    USERS ||--o{ REPORTS : generates
    USERS ||--o{ AGENT_CONVERSATIONS : starts
    USERS ||--o{ ACTIVITY_LOGS : triggers
    MODEL_VERSIONS ||--o{ INSPECTIONS : evaluates
    BATCH_JOBS ||--o{ INSPECTIONS : groups
    INSPECTIONS ||--o{ IMAGE_ASSETS : stores
    INSPECTIONS ||--o{ DETECTIONS : contains
    AGENT_CONVERSATIONS ||--o{ AGENT_MESSAGES : has
```

## Key Architectural Decisions
1. **Inference Decoupling**: `ml/inference/engine.py` runs YOLO11 through `onnxruntime` by default (fast CPU execution without requiring GPU runtime) while supporting `ultralytics` PyTorch checkpoints interchangeably.
2. **Leakage-Free Data Governance**: Raw Roboflow splits contained cross-split source image overlap. Our preprocessing pipeline clusters images by canonical source stem, exact MD5, and perceptual dHash (`hamming <= 3`) before generating stratified 80/10/10 splits.
3. **Dataset Compatibility Separation**: DME Fabric (97 classification-only images) is strictly kept out of YOLO detection training and used exclusively as an independent cross-domain external validation benchmark.
4. **Grounded Agentic Design**: The Textile Style Guide agent executes 8 real Python tools against live inference, database queries, PDF reporting, and FAISS RAG retrieval. Every tool execution trace and citation is persisted in `agent_messages` and displayed transparently in the UI.
5. **Security-by-Default**: Bcrypt password hashing, JWT revocation table (`revoked_tokens`), 5-attempt account lockout, strict image decoding/pixel limits, owner-scoped image serving, CSV formula-injection neutralization, and document prompt-injection sanitization.
