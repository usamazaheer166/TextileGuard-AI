export interface User {
  id: string;
  email: string;
  full_name: string;
  role: 'admin' | 'user';
  is_active: boolean;
  created_at: string;
  last_login_at?: string | null;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: User;
}

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  id?: number | null;
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: BBox;
}

export interface QualityDecision {
  recommendation: 'pass' | 'review' | 'reject';
  effective_decision: 'pass' | 'review' | 'reject';
  severity_score: number;
  reasons: string[];
  override?: 'pass' | 'review' | 'reject' | null;
  override_reason?: string | null;
  overridden_at?: string | null;
  disclaimer: string;
}

export interface Inspection {
  id: string;
  batch_job_id?: string | null;
  status: 'completed' | 'failed';
  outcome: 'defects_detected' | 'no_defects_detected' | 'failed';
  original_filename: string;
  created_at: string;
  confidence_threshold: number;
  iou_threshold: number;
  image_width?: number | null;
  image_height?: number | null;
  detection_count: number;
  inference_ms?: number | null;
  is_saved: boolean;
  notes?: string | null;
  error_message?: string | null;
  detections: Detection[];
  class_counts: Record<string, number>;
  decision: QualityDecision;
  model?: { id: string; name: string; version: string; sha256: string } | null;
  owner?: { id: string; email: string; full_name: string } | null;
  image_urls: Record<string, string>;
}

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

export interface BatchJob {
  id: string;
  name: string;
  status: string;
  total_files: number;
  succeeded_files: number;
  failed_files: number;
  total_defects: number;
  decision_counts: { pass: number; review: number; reject: number };
  failures: Array<{ filename: string; error: string; status_code?: number }>;
  created_at: string;
  completed_at?: string | null;
  items: Inspection[];
}

export interface SummaryStats {
  inspections: number;
  inspections_with_defects: number;
  inspections_without_defects: number;
  failed_inspections: number;
  defects_detected: number;
  defect_rate_pct: number;
  average_inference_ms: number | null;
  batch_jobs: number;
  knowledge_documents: number;
  decision_distribution: { pass: number; review: number; reject: number };
  defect_distribution: Array<{ class_name: string; count: number; average_confidence: number }>;
  trend: Array<{ date: string; inspections: number; defects: number }>;
}

export interface ToolTrace {
  tool: string;
  arguments: Record<string, unknown>;
  status: string;
  summary: string;
  duration_ms?: number;
  step?: number;
  output?: Record<string, unknown>;
}

export interface Citation {
  source: string;
  section: string;
  score: number;
  chunk_id: string;
}

export interface ProviderInfo {
  provider: string;
  model: string;
  configured?: boolean;
  live_verified?: boolean;
  reasoning_mode?: string;
  steps_executed?: number;
  key_masked?: string | null;
  fallback_used?: boolean;
  fallback_reason?: string;
  last_error?: string | null;
  note?: string;
}

export interface AgentMessage {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  tool_calls: ToolTrace[];
  citations: Citation[];
  provider_info?: ProviderInfo | null;
  inspection_id?: string | null;
  created_at: string;
}

export interface AgentConversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: AgentMessage[];
}

export interface KnowledgeDocument {
  id: string;
  filename: string;
  title: string;
  content_type: string;
  size_bytes: number;
  chunk_count: number;
  redactions_count: number;
  created_at: string;
}

export interface ReportLogItem {
  id: string;
  type: string;
  format: string;
  rows: number;
  created_at: string;
  inspection_id?: string | null;
  batch_job_id?: string | null;
}

export interface DecisionRules {
  reject_high_conf: number;
  reject_total_defects: number;
  reject_needle_mark_count: number;
  reject_severity_score: number;
  uncertainty_margin: number;
}

export interface ModelInfo {
  loaded: boolean;
  name?: string;
  version?: string;
  backend?: string;
  file_name?: string;
  file_size_mb?: number;
  sha256?: string;
  classes?: string[];
  input_size?: number;
  default_confidence?: number;
  default_confidence_validated?: boolean;
  validation_metrics?: Record<string, any>;
  test_metrics?: Record<string, any>;
  per_class_test?: Record<string, { precision: number; recall: number; f1: number; ap50: number; ap50_95: number }>;
  training?: Record<string, any>;
  dataset?: string;
  comparison?: Record<string, any>;
  accuracy_boost?: Record<string, any>;
  efficientnet_b0?: Record<string, any>;
  dataset_audit?: Record<string, any>;
  disclaimer: string;
  max_upload_mb?: number;
  max_batch_files?: number;
}
