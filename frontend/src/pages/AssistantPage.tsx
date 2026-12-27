import React, { useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  Activity,
  BookOpen,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Download,
  ExternalLink,
  FileText,
  ImagePlus,
  KeyRound,
  MessageSquarePlus,
  Send,
  Settings2,
  Sparkles,
  Trash2,
  Wrench,
  X,
  Zap,
} from 'lucide-react';
import { api, downloadAuthedFile } from '../api/client';
import type { AgentConversation, AgentMessage, ToolTrace } from '../api/types';
import { AuthedImage, DecisionBadge, SectionHeader } from '../components/ui';
import { useAuth } from '../lib/auth';

const QUICK_PROMPTS = [
  'Analyze my defect trends, explain the most frequent defect from the knowledge base, and generate a PDF report',
  'Summarize my last 10 inspections and highlight any REJECT decisions',
  'Explain needle_mark and missing_yarn root causes & loom fixes with RAG citations',
  'Show active YOLO11s (800px) model metrics vs HOG+SVM baseline and known limitations',
  'Meri pichli inspections dekho aur batao konsa defect sab se zyada aa raha hai aur uska hal kya hai?',
];

function renderInlineMarkdown(text: string): React.ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  return parts.map((p, i) => {
    if (p.startsWith('**') && p.endsWith('**')) return <strong key={i} className="font-semibold text-white">{p.slice(2, -2)}</strong>;
    if (p.startsWith('`') && p.endsWith('`')) return <code key={i} className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[11px] text-cyan-300">{p.slice(1, -1)}</code>;
    if (p.startsWith('*') && p.endsWith('*') && p.length > 2) return <em key={i} className="text-slate-300">{p.slice(1, -1)}</em>;
    return <React.Fragment key={i}>{p}</React.Fragment>;
  });
}

function FormattedReply({ content }: { content: string }) {
  const lines = content.split('\n');
  return (
    <div className="space-y-1.5">
      {lines.map((line, idx) => {
        const t = line.trim();
        if (!t) return <div key={idx} className="h-1" />;
        if (t.startsWith('## ')) {
          return <h3 key={idx} className="pt-1.5 text-base font-bold text-white">{renderInlineMarkdown(t.slice(3))}</h3>;
        }
        if (t.startsWith('### ')) {
          return <h4 key={idx} className="pt-1 text-sm font-bold text-cyan-300">{renderInlineMarkdown(t.slice(4))}</h4>;
        }
        if (t.startsWith('> ')) {
          return <p key={idx} className="border-l-2 border-cyan-500/50 pl-3 text-xs italic text-slate-400">{renderInlineMarkdown(t.slice(2))}</p>;
        }
        if (t.startsWith('- ') || t.startsWith('* ')) {
          return (
            <div key={idx} className="flex items-start gap-2 text-xs leading-relaxed text-slate-200">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
              <span>{renderInlineMarkdown(t.slice(2))}</span>
            </div>
          );
        }
        const numMatch = t.match(/^(\d+)\.\s+(.*)$/);
        if (numMatch) {
          return (
            <div key={idx} className="flex items-start gap-2 text-xs leading-relaxed text-slate-200">
              <span className="mt-0.5 font-mono text-[11px] font-bold text-cyan-400">{numMatch[1]}.</span>
              <span>{renderInlineMarkdown(numMatch[2])}</span>
            </div>
          );
        }
        return <p key={idx} className="text-sm leading-relaxed">{renderInlineMarkdown(t)}</p>;
      })}
    </div>
  );
}

function ActionCards({ traces }: { traces: ToolTrace[] }) {
  if (!traces || traces.length === 0) return null;

  const inspTrace = traces.find((t) => t.tool === 'inspect_fabric_image' && t.status === 'ok' && t.output?.inspection_id);
  const reportTrace = traces.find((t) => t.tool === 'generate_report' && t.status === 'ok' && t.output?.download_url);

  if (!inspTrace && !reportTrace) return null;

  const inspOut = inspTrace?.output as any;
  const repOut = reportTrace?.output as any;

  return (
    <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
      {inspOut && (
        <div className="flex items-center gap-3 rounded-xl border border-cyan-500/30 bg-[#050A18] p-2.5">
          {inspOut.image_urls?.annotated && (
            <div className="h-16 w-16 shrink-0 overflow-hidden rounded-lg border border-slate-700 bg-black">
              <AuthedImage src={inspOut.image_urls.annotated} alt={inspOut.filename} className="h-full w-full object-cover" />
            </div>
          )}
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <span className="truncate text-xs font-semibold text-white">{inspOut.filename}</span>
              {inspOut.decision?.recommendation && <DecisionBadge decision={inspOut.decision.recommendation} />}
            </div>
            <p className="mt-1 font-mono text-[11px] text-slate-400">
              {inspOut.detection_count} defect(s) · {Math.round(inspOut.inference_ms || 0)} ms
            </p>
            <Link
              to={`/history`}
              className="mt-1 inline-flex items-center gap-1 text-[11px] font-medium text-cyan-300 hover:underline"
            >
              View in History <ExternalLink className="h-3 w-3" />
            </Link>
          </div>
        </div>
      )}

      {repOut && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-300">
              <FileText className="h-4 w-4" />
            </div>
            <div>
              <p className="text-xs font-semibold text-white">
                {String(repOut.report_type || 'inspection').toUpperCase()} Report ({String(repOut.format || 'pdf').toUpperCase()})
              </p>
              <p className="font-mono text-[10px] text-slate-400">{repOut.row_count ?? 0} detection row(s) ready</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => downloadAuthedFile(repOut.download_url, `textileguard_report.${repOut.format || 'pdf'}`)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/20 px-3 py-1.5 text-xs font-semibold text-emerald-200 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/30"
          >
            <Download className="h-3.5 w-3.5" /> Download
          </button>
        </div>
      )}
    </div>
  );
}

function ToolTraceAccordion({ traces, providerInfo }: { traces: ToolTrace[]; providerInfo?: AgentMessage['provider_info'] }) {
  const [open, setOpen] = useState(false);
  if (!traces || traces.length === 0) return null;
  const totalMs = Math.round(traces.reduce((acc, t) => acc + (t.duration_ms || 0), 0));
  return (
    <div className="mt-3 rounded-xl border border-cyan-500/25 bg-[#060C1A]/90">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-xs font-medium text-cyan-300"
      >
        <span className="flex flex-wrap items-center gap-2 text-left">
          <Wrench className="h-3.5 w-3.5 shrink-0" />
          <span>
            Executed {traces.length} live tool{traces.length > 1 ? 's' : ''}:{' '}
            <span className="font-mono text-cyan-200">{traces.map((t) => t.tool).join(' → ')}</span>
          </span>
        </span>
        <span className="flex shrink-0 items-center gap-2">
          {providerInfo?.provider === 'gemini' && !providerInfo?.fallback_used && (
            <span className="rounded bg-violet-500/20 px-1.5 py-0.5 font-mono text-[10px] text-violet-300">
              Gemini ReAct{providerInfo.steps_executed ? ` · ${providerInfo.steps_executed} step${providerInfo.steps_executed > 1 ? 's' : ''}` : ''}
            </span>
          )}
          {totalMs > 0 && (
            <span className="inline-flex items-center gap-1 font-mono text-[10px] text-slate-400">
              <Clock className="h-3 w-3" /> {totalMs}ms
            </span>
          )}
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
        </span>
      </button>
      {open && (
        <div className="space-y-2 border-t border-slate-800 p-3 text-xs">
          {traces.map((t, idx) => (
            <div key={idx} className="rounded-lg border border-slate-800 bg-[#040814] p-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                    Step {t.step || idx + 1}
                  </span>
                  <span className="font-mono font-semibold text-cyan-300">{t.tool}</span>
                </div>
                <div className="flex items-center gap-2">
                  {typeof t.duration_ms === 'number' && t.duration_ms > 0 && (
                    <span className="font-mono text-[10px] text-slate-400">{t.duration_ms} ms</span>
                  )}
                  <span className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${t.status === 'ok' ? 'bg-emerald-500/15 text-emerald-300' : 'bg-rose-500/15 text-rose-300'}`}>
                    {t.status.toUpperCase()}
                  </span>
                </div>
              </div>
              {t.arguments && Object.keys(t.arguments).length > 0 && (
                <p className="mt-1 font-mono text-[10px] text-slate-400">
                  args: {JSON.stringify(t.arguments)}
                </p>
              )}
              <p className="mt-1 text-slate-300">{t.summary}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function AssistantPage() {
  const qc = useQueryClient();
  const { user } = useAuth();
  const [searchParams] = useSearchParams();
  const linkedInspection = searchParams.get('inspection');
  const fileRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const { data: info } = useQuery({ queryKey: ['agent-info'], queryFn: api.agentInfo });
  const { data: convs } = useQuery({ queryKey: ['agent-convs'], queryFn: api.listConversations });

  const [activeId, setActiveId] = useState<string | null>(null);
  const [localMessages, setLocalMessages] = useState<AgentMessage[]>([]);
  const [input, setInput] = useState('');
  const [attachedFile, setAttachedFile] = useState<File | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Gemini Provider Configuration & Live Verification state
  const [showConfig, setShowConfig] = useState(false);
  const [geminiKey, setGeminiKey] = useState('');
  const [geminiModel, setGeminiModel] = useState('gemini-3.5-flash-lite');
  const [testingConn, setTestingConn] = useState(false);
  const [connResult, setConnResult] = useState<{ ok: boolean; message: string } | null>(null);

  const activeConv: AgentConversation | undefined = convs?.find((c) => c.id === activeId);
  const messages = activeConv ? activeConv.messages : localMessages;

  useEffect(() => {
    if (info?.provider?.provider === 'gemini' && info.provider.model) {
      setGeminiModel(info.provider.model);
    }
  }, [info]);

  useEffect(() => {
    if (linkedInspection) {
      setInput(`Explain the detected defects and quality decision for inspection ${linkedInspection}`);
    }
  }, [linkedInspection]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, sending]);

  const sendMessage = async (textOverride?: string) => {
    const prompt = (textOverride ?? input).trim();
    if (!prompt && !attachedFile) return;
    setSending(true);
    setError(null);
    const displayPrompt = prompt || `Inspect attached fabric image (${attachedFile?.name}) and explain detected defects.`;
    if (!activeConv) {
      setLocalMessages((prev) => [
        ...prev,
        { id: Date.now(), role: 'user', content: displayPrompt, tool_calls: [], citations: [], created_at: new Date().toISOString() },
      ]);
    }
    setInput('');
    const fileToSend = attachedFile;
    setAttachedFile(null);

    try {
      const res = fileToSend
        ? await api.chatWithImage(fileToSend, displayPrompt, activeId)
        : await api.chatText({
            message: displayPrompt,
            conversation_id: activeId,
            inspection_id: linkedInspection || undefined,
          });
      setActiveId(res.conversation_id);
      setLocalMessages((prev) => [...prev, res.message]);
      qc.invalidateQueries({ queryKey: ['agent-convs'] });
      qc.invalidateQueries({ queryKey: ['summary'] });
    } catch (err: any) {
      setError(err?.message || 'Agent request failed.');
    } finally {
      setSending(false);
    }
  };

  const testProvider = async () => {
    setTestingConn(true);
    setConnResult(null);
    try {
      const res = await api.verifyAgentProvider();
      setConnResult({ ok: res.verification.ok, message: res.verification.message });
      qc.invalidateQueries({ queryKey: ['agent-info'] });
    } catch (err: any) {
      setConnResult({ ok: false, message: err?.message || 'Connection test failed.' });
    } finally {
      setTestingConn(false);
    }
  };

  const saveGeminiConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    setTestingConn(true);
    setConnResult(null);
    try {
      const res = await api.updateAgentProvider({
        llm_provider: 'gemini',
        gemini_api_key: geminiKey.trim() || undefined,
        gemini_model: geminiModel,
      });
      setGeminiKey('');
      setConnResult({ ok: res.verification.ok, message: res.verification.message });
      qc.invalidateQueries({ queryKey: ['agent-info'] });
    } catch (err: any) {
      setConnResult({ ok: false, message: err?.message || 'Failed to save Gemini config.' });
    } finally {
      setTestingConn(false);
    }
  };

  const startNew = () => {
    setActiveId(null);
    setLocalMessages([]);
    setAttachedFile(null);
    setError(null);
  };

  const removeConv = async (id: string) => {
    await api.deleteConversation(id);
    if (activeId === id) startNew();
    qc.invalidateQueries({ queryKey: ['agent-convs'] });
  };

  const isGemini = info?.provider?.provider === 'gemini';

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <SectionHeader
        title="Textile Style Guide — Agentic AI Assistant"
        subtitle="Multi-turn ReAct agent with native Google Gemini function calling, multimodal YOLO11s vision grounding, live analytics, PDF reporting & FAISS RAG."
        action={
          <div className="flex flex-wrap items-center gap-2">
            {info && (
              <span
                className={`inline-flex items-center gap-2 rounded-xl border px-3 py-1.5 font-mono text-xs ${
                  isGemini
                    ? 'border-violet-500/40 bg-violet-500/15 text-violet-200'
                    : 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
                }`}
              >
                <Zap className="h-3.5 w-3.5" />
                {isGemini ? `Gemini (${info.provider.model})` : 'Local Grounded'} · {info.tools.length} Tools · {info.knowledge_chunks_indexed} RAG
              </span>
            )}
            <button
              type="button"
              onClick={testProvider}
              disabled={testingConn}
              className="tg-btn-secondary py-1.5 text-xs"
            >
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              {testingConn ? 'Testing…' : 'Test Connection'}
            </button>
            {user?.role === 'admin' && (
              <button
                type="button"
                onClick={() => setShowConfig((v) => !v)}
                className="tg-btn-secondary py-1.5 text-xs"
              >
                <Settings2 className="h-3.5 w-3.5 text-cyan-400" /> Configure Gemini
              </button>
            )}
          </div>
        }
      />

      {connResult && (
        <div
          className={`flex items-center justify-between rounded-xl border px-4 py-2.5 text-xs ${
            connResult.ok
              ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'
              : 'border-rose-500/40 bg-rose-500/10 text-rose-200'
          }`}
        >
          <span className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            {connResult.message}
          </span>
          <button type="button" onClick={() => setConnResult(null)} className="hover:text-white">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {showConfig && user?.role === 'admin' && (
        <form
          onSubmit={saveGeminiConfig}
          className="tg-panel grid gap-3 border-violet-500/30 p-4 md:grid-cols-12"
        >
          <div className="md:col-span-5">
            <label className="mb-1 flex items-center gap-1.5 text-xs font-medium text-slate-300">
              <KeyRound className="h-3.5 w-3.5 text-violet-400" />
              Google Gemini API Key {info?.provider?.key_masked ? `(saved: ${info.provider.key_masked})` : ''}
            </label>
            <input
              type="password"
              value={geminiKey}
              onChange={(e) => setGeminiKey(e.target.value)}
              placeholder={info?.provider?.key_masked ? 'Leave blank to keep saved key, or paste new key' : 'AIzaSy...'}
              className="tg-input w-full text-xs"
            />
            <p className="mt-1 text-[10px] text-slate-400">Stored strictly in local gitignored `.env` — never committed to GitHub.</p>
          </div>
          <div className="md:col-span-4">
            <label className="mb-1 block text-xs font-medium text-slate-300">Gemini Model</label>
            <select
              value={geminiModel}
              onChange={(e) => setGeminiModel(e.target.value)}
              className="tg-input w-full text-xs"
            >
              <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite (Recommended · Fast Verified ReAct)</option>
              <option value="gemini-flash-lite-latest">gemini-flash-lite-latest (Auto-Latest Lite)</option>
              <option value="gemini-3.8-flash">gemini-3.8-flash (High Capability Flash)</option>
              <option value="gemini-flash-latest">gemini-flash-latest (Auto-Latest Flash)</option>
            </select>
          </div>
          <div className="flex items-end gap-2 md:col-span-3">
            <button type="submit" disabled={testingConn} className="tg-btn-primary w-full justify-center py-2 text-xs">
              {testingConn ? 'Saving & Verifying…' : 'Save & Verify Live'}
            </button>
          </div>
        </form>
      )}

      <div className="grid gap-5 lg:grid-cols-12" style={{ minHeight: '640px' }}>
        {/* Conversations Sidebar */}
        <div className="tg-panel flex flex-col p-4 lg:col-span-3">
          <button type="button" onClick={startNew} className="tg-btn-primary w-full justify-center py-2.5 text-xs">
            <MessageSquarePlus className="h-4 w-4" /> New Agent Session
          </button>

          <p className="mt-4 text-[11px] font-semibold uppercase tracking-wider text-slate-400">Saved Sessions</p>
          <div className="mt-2 flex-1 space-y-1.5 overflow-y-auto">
            {convs && convs.length > 0 ? (
              convs.map((c) => (
                <div
                  key={c.id}
                  onClick={() => setActiveId(c.id)}
                  className={`group flex cursor-pointer items-center justify-between rounded-xl border px-3 py-2.5 text-xs transition ${
                    activeId === c.id ? 'border-cyan-500/50 bg-cyan-500/10 text-cyan-200' : 'border-transparent bg-[#070D1D] text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <span className="truncate pr-2">{c.title}</span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      removeConv(c.id);
                    }}
                    className="opacity-0 transition group-hover:opacity-100 hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            ) : (
              <p className="py-6 text-center text-xs text-slate-500">No prior conversations yet.</p>
            )}
          </div>

          {info && (
            <div className="mt-4 rounded-xl border border-slate-800 bg-[#070D1D] p-3 text-[11px] text-slate-400">
              <p className="font-semibold text-slate-200">Active Agent Tools (8)</p>
              <div className="mt-1.5 flex flex-wrap gap-1">
                {info.tools.map((t) => (
                  <span key={t.name} className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                    {t.name}
                  </span>
                ))}
              </div>
              <p className="mt-2 text-[10px] leading-relaxed text-slate-500">
                Supports English, Urdu &amp; Roman Urdu with multi-turn memory.
              </p>
            </div>
          )}
        </div>

        {/* Chat Workspace */}
        <div className="tg-panel flex flex-col overflow-hidden lg:col-span-9">
          <div className="flex-1 space-y-4 overflow-y-auto p-5">
            {messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center py-8 text-center">
                <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-400/20 via-violet-500/20 to-blue-600/20 text-cyan-300 ring-1 ring-cyan-500/30">
                  <Bot className="h-7 w-7" />
                </div>
                <h3 className="text-lg font-bold text-white">Ask Textile Style Guide</h3>
                <p className="mt-1.5 max-w-lg text-xs text-slate-400">
                  Attach a fabric photo for multimodal YOLO11s + Gemini visual root-cause inspection, chain analytics + RAG
                  queries, generate 1-click PDF reports, or ask follow-up questions in English, Urdu, or Roman Urdu.
                </p>
                <div className="mt-6 flex max-w-2xl flex-wrap justify-center gap-2">
                  {QUICK_PROMPTS.map((qp) => (
                    <button
                      key={qp}
                      type="button"
                      onClick={() => sendMessage(qp)}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#070D1D] px-3 py-2 text-left text-xs text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
                    >
                      <Sparkles className="h-3.5 w-3.5 shrink-0 text-cyan-400" /> {qp}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((m) => (
                <div key={m.id} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  <div
                    className={`max-w-[88%] rounded-2xl px-4 py-3.5 text-sm leading-relaxed ${
                      m.role === 'user'
                        ? 'bg-gradient-to-r from-cyan-600 to-blue-600 text-white'
                        : 'border border-slate-800 bg-[#070D1D] text-slate-200'
                    }`}
                  >
                    {m.role === 'assistant' ? <FormattedReply content={m.content} /> : <div className="whitespace-pre-wrap">{m.content}</div>}
                    {m.role === 'assistant' && <ActionCards traces={m.tool_calls} />}
                    {m.role === 'assistant' && <ToolTraceAccordion traces={m.tool_calls} providerInfo={m.provider_info} />}
                    {m.role === 'assistant' && m.citations && m.citations.length > 0 && (
                      <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-slate-800/80 pt-2.5">
                        <BookOpen className="h-3.5 w-3.5 text-cyan-400" />
                        {m.citations.map((c, idx) => (
                          <span key={idx} className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                            {c.source} · {c.section.slice(0, 28)} ({c.score.toFixed(2)})
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}
            {sending && (
              <div className="flex justify-start">
                <div className="flex items-center gap-2 rounded-2xl border border-cyan-500/30 bg-[#070D1D] px-4 py-3 text-xs text-cyan-300">
                  <Sparkles className="h-3.5 w-3.5 animate-pulse" />
                  {isGemini
                    ? 'Gemini ReAct agent reasoning & executing live tools…'
                    : 'Orchestrating live tools & querying FAISS RAG index…'}
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>

          {error && <div className="mx-5 mb-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>}

          {/* Input Bar */}
          <div className="border-t border-slate-800/80 bg-[#060C1A] p-4">
            {attachedFile && (
              <div className="mb-2 inline-flex items-center gap-2 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs text-cyan-200">
                <ImagePlus className="h-3.5 w-3.5" />
                <span>Attached for live YOLO11s + Gemini inspection: {attachedFile.name}</span>
                <button type="button" onClick={() => setAttachedFile(null)} className="hover:text-white">
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            )}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage();
              }}
              className="flex items-center gap-2"
            >
              <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => setAttachedFile(e.target.files?.[0] || null)} />
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="tg-btn-secondary px-3 py-2.5"
                title="Attach fabric image for multimodal YOLO11s + Gemini inspection"
              >
                <ImagePlus className="h-4 w-4 text-cyan-400" />
              </button>
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask in English, Urdu, or Roman Urdu — or attach a fabric image..."
                className="tg-input flex-1"
              />
              <button type="submit" disabled={sending} className="tg-btn-primary px-4 py-2.5">
                <Send className="h-4 w-4" /> Send
              </button>
            </form>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
