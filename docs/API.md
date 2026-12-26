# TextileGuard AI — REST API Reference (`/api/v1`)

Interactive OpenAPI documentation is automatically served at `/docs` (Swagger UI) and `/redoc`.

## Authentication
All protected endpoints require an `Authorization: Bearer <access_token>` header obtained from `/api/v1/auth/login` or `/api/v1/auth/register`.

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness probe |
| `GET` | `/health/ready` | Public | Readiness check (database, vision model, FAISS RAG index) |
| `GET` | `/api/v1/model` | Public | Active model metadata, SHA-256, held-out metrics, baseline comparison, dataset audit |
| `POST` | `/api/v1/auth/register` | Public | Register a new inspector account and receive a JWT |
| `POST` | `/api/v1/auth/login` | Public | Authenticate (5-attempt lockout protection) |
| `POST` | `/api/v1/auth/logout` | Bearer | Revoke current JWT server-side (`revoked_tokens`) |
| `GET` / `PATCH` | `/api/v1/auth/me` | Bearer | Read or update current user profile |
| `POST` | `/api/v1/auth/change-password` | Bearer | Change account password |

## Fabric Inspection & Batch Processing

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/api/v1/inspections` | Bearer | Single image upload (`multipart/form-data`), real YOLO11 inference, Quality Decision Engine evaluation, saves original/annotated/thumbnail assets |
| `POST` | `/api/v1/inspections/batch` | Bearer | Multi-image upload (up to 25 files), creates persistent `BatchJob`, isolates invalid files without failing the batch |
| `GET` | `/api/v1/inspections/batches` | Bearer | List user batch processing runs |
| `GET` | `/api/v1/inspections/batches/{id}/export.xlsx` | Bearer | Download formatted Excel workbook for a batch job |
| `GET` | `/api/v1/inspections/batches/{id}/export.csv` | Bearer | Download formula-safe CSV for a batch job |
| `GET` | `/api/v1/inspections` | Bearer | Paginated inspection history with `search`, `defect_class`, `outcome`, `decision`, `date_from`, `date_to` filters |
| `GET` / `PATCH` / `DELETE` | `/api/v1/inspections/{id}` | Bearer | Inspect details, save notes, apply/clear manual Pass/Review/Reject override, or delete |
| `GET` | `/api/v1/inspections/{id}/images/{kind}` | Bearer | Owner/admin-scoped image streaming (`original`, `annotated`, `thumbnail`) |
| `GET` | `/api/v1/inspections/{id}/report.pdf` | Bearer | Branded single-inspection PDF report with annotated preview & decision rationale |
| `GET` | `/api/v1/inspections/{id}/report.csv` | Bearer | Single-inspection CSV export |

## Textile Style Guide — Agentic AI & RAG Knowledge Base

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/v1/agent/info` | Public | Active LLM provider mode, 8 registered tools, indexed FAISS chunk count |
| `GET` | `/api/v1/agent/conversations` | Bearer | List persistent agent sessions |
| `DELETE` | `/api/v1/agent/conversations/{id}` | Bearer | Delete an agent session |
| `POST` | `/api/v1/agent/chat` | Bearer | Send prompt to Textile Style Guide (executes live tools + FAISS RAG + guardrails) |
| `POST` | `/api/v1/agent/chat-with-image` | Bearer | Upload fabric image directly into agent chat to invoke `inspect_fabric_image` |
| `GET` / `POST` | `/api/v1/knowledge/documents` | Bearer | List or upload PDF/TXT/Markdown knowledge documents (sanitized & indexed in FAISS) |
| `DELETE` | `/api/v1/knowledge/documents/{id}` | Bearer | Delete document and rebuild FAISS index |
| `GET` | `/api/v1/knowledge/search?q=...` | Bearer | Run live FAISS similarity search with chunk scores & citations |

## Analytics, Settings & Administration

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/v1/reports/summary` | Bearer | Live defect analytics, Pass/Review/Reject distribution, daily trend |
| `GET` | `/api/v1/reports/summary.pdf` | Bearer | Download executive quality summary PDF |
| `GET` | `/api/v1/reports/history.csv` | Bearer | Download filtered inspection history CSV |
| `GET` | `/api/v1/reports` | Bearer | List generated report audit log |
| `GET` / `PUT` | `/api/v1/settings/decision-rules` | Bearer | Read or update Quality Decision Engine thresholds |
| `GET` / `POST` / `PATCH` | `/api/v1/admin/users` | Admin | Manage accounts, roles, and active status |
| `GET` | `/api/v1/admin/stats` | Admin | Global platform statistics & active model health |
| `GET` | `/api/v1/admin/activity` | Admin | Platform security & operations audit log |
