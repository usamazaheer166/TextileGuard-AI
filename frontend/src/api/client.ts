import type {
  AgentConversation,
  AgentMessage,
  BatchJob,
  DecisionRules,
  Inspection,
  KnowledgeDocument,
  ModelInfo,
  Page,
  ReportLogItem,
  SummaryStats,
  TokenResponse,
  User,
} from './types';

const TOKEN_KEY = 'tg_access_token';
const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(init.headers || {});
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (!(init.body instanceof FormData) && !headers.has('Content-Type') && init.body) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (res.status === 204) return undefined as T;
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      /* ignore */
    }
    throw new ApiError(msg, res.status);
  }
  return res.json() as Promise<T>;
}

export async function downloadAuthedFile(path: string, fallbackName: string) {
  const token = getToken();
  const res = await fetch(`${API_BASE}${path}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new ApiError(`Download failed (${res.status})`, res.status);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fallbackName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function fetchAuthedImageUrl(path: string): Promise<string> {
  const token = getToken();
  const res = await fetch(`${API_BASE}${path}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new ApiError('Image load failed', res.status);
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export const api = {
  // System & Model
  health: () => request<{ status: string }>('/health'),
  modelInfo: () => request<ModelInfo>('/api/v1/model'),

  // Auth
  login: (email: string, password: string) =>
    request<TokenResponse>('/api/v1/auth/login', { method: 'POST', body: JSON.stringify({ email, password }) }),
  register: (email: string, password: string, full_name: string) =>
    request<TokenResponse>('/api/v1/auth/register', { method: 'POST', body: JSON.stringify({ email, password, full_name }) }),
  logout: () => request<void>('/api/v1/auth/logout', { method: 'POST' }),
  me: () => request<User>('/api/v1/auth/me'),
  updateMe: (full_name: string) => request<User>('/api/v1/auth/me', { method: 'PATCH', body: JSON.stringify({ full_name }) }),
  changePassword: (current_password: string, new_password: string) =>
    request<void>('/api/v1/auth/change-password', { method: 'POST', body: JSON.stringify({ current_password, new_password }) }),

  // Inspections
  inspectImage: (file: File, confidence?: number, iou?: number, mode: 'standard' | 'high_precision' = 'standard') => {
    const fd = new FormData();
    fd.append('file', file);
    if (confidence !== undefined) fd.append('confidence', String(confidence));
    if (iou !== undefined) fd.append('iou', String(iou));
    fd.append('mode', mode);
    fd.append('auto_save', 'true');
    return request<Inspection>('/api/v1/inspections', { method: 'POST', body: fd });
  },
  listSamples: () => request<Array<{ id: string; filename: string; title: string; expected_class: string; detections_preview: number; url: string }>>('/api/v1/samples'),
  inspectBatch: (files: File[], batchName: string, confidence?: number, iou?: number) => {
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    fd.append('batch_name', batchName);
    if (confidence !== undefined) fd.append('confidence', String(confidence));
    if (iou !== undefined) fd.append('iou', String(iou));
    return request<BatchJob>('/api/v1/inspections/batch', { method: 'POST', body: fd });
  },
  listBatches: () => request<BatchJob[]>('/api/v1/inspections/batches'),
  listInspections: (params: Record<string, string | number | boolean | undefined> = {}) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') q.set(k, String(v));
    });
    return request<Page<Inspection>>(`/api/v1/inspections?${q.toString()}`);
  },
  getInspection: (id: string) => request<Inspection>(`/api/v1/inspections/${id}`),
  patchInspection: (
    id: string,
    body: { is_saved?: boolean; notes?: string; decision_override?: 'pass' | 'review' | 'reject'; decision_override_reason?: string; clear_override?: boolean }
  ) => request<Inspection>(`/api/v1/inspections/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteInspection: (id: string) => request<void>(`/api/v1/inspections/${id}`, { method: 'DELETE' }),

  // Analytics & Reports
  summary: () => request<SummaryStats>('/api/v1/reports/summary'),
  reportLog: () => request<ReportLogItem[]>('/api/v1/reports'),

  // Agent (Textile Style Guide)
  agentInfo: () => request<{ name: string; provider: any; tools: Array<{ name: string; description: string }>; knowledge_chunks_indexed: number }>('/api/v1/agent/info'),
  verifyAgentProvider: () => request<{ verification: { ok: boolean; provider: string; model: string; latency_ms: number; message: string }; provider: any }>('/api/v1/agent/verify-provider', { method: 'POST' }),
  updateAgentProvider: (body: { llm_provider: string; gemini_api_key?: string; gemini_model: string }) =>
    request<{ verification: { ok: boolean; provider: string; model: string; latency_ms: number; message: string }; provider: any }>('/api/v1/agent/provider-config', {
      method: 'PUT',
      body: JSON.stringify(body),
    }),
  listConversations: () => request<AgentConversation[]>('/api/v1/agent/conversations'),
  deleteConversation: (id: string) => request<void>(`/api/v1/agent/conversations/${id}`, { method: 'DELETE' }),
  chatText: (payload: { message: string; conversation_id?: string | null; inspection_id?: string | null; batch_id?: string | null }) =>
    request<{ conversation_id: string; message: AgentMessage; guardrail_triggered: boolean }>('/api/v1/agent/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  chatWithImage: (file: File, message: string, conversationId?: string | null) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('message', message);
    if (conversationId) fd.append('conversation_id', conversationId);
    return request<{ conversation_id: string; message: AgentMessage; guardrail_triggered: boolean }>('/api/v1/agent/chat-with-image', {
      method: 'POST',
      body: fd,
    });
  },

  // Knowledge Base
  listKnowledge: () => request<KnowledgeDocument[]>('/api/v1/knowledge/documents'),
  uploadKnowledge: (file: File, title?: string) => {
    const fd = new FormData();
    fd.append('file', file);
    if (title) fd.append('title', title);
    return request<KnowledgeDocument>('/api/v1/knowledge/documents', { method: 'POST', body: fd });
  },
  deleteKnowledge: (id: string) => request<void>(`/api/v1/knowledge/documents/${id}`, { method: 'DELETE' }),
  searchKnowledge: (q: string) => request<{ query: string; hits: Array<{ chunk_id: string; source: string; section: string; score: number; excerpt: string }> }>(`/api/v1/knowledge/search?q=${encodeURIComponent(q)}`),

  // Decision Settings
  getDecisionRules: () => request<{ rules: DecisionRules; note: string }>('/api/v1/settings/decision-rules'),
  updateDecisionRules: (rules: DecisionRules) =>
    request<{ rules: DecisionRules; updated: boolean }>('/api/v1/settings/decision-rules', {
      method: 'PUT',
      body: JSON.stringify(rules),
    }),

  // Admin
  adminUsers: (search = '') => request<Page<User>>(`/api/v1/admin/users?search=${encodeURIComponent(search)}&page_size=50`),
  adminCreateUser: (body: { email: string; full_name: string; password: string; role: 'admin' | 'user' }) =>
    request<User>('/api/v1/admin/users', { method: 'POST', body: JSON.stringify(body) }),
  adminUpdateUser: (id: string, body: { role?: 'admin' | 'user'; is_active?: boolean; full_name?: string }) =>
    request<User>(`/api/v1/admin/users/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  adminActivity: () => request<{ items: Array<{ id: number; action: string; user_email: string | null; entity_type: string | null; created_at: string; details: any }>; total: number }>('/api/v1/admin/activity?page_size=50'),
};
