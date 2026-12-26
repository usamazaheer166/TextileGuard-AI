import React, { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  BookOpen,
  Bot,
  ChevronDown,
  ChevronRight,
  ImagePlus,
  MessageSquarePlus,
  Send,
  Sparkles,
  Trash2,
  Wrench,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { AgentConversation, AgentMessage } from '../api/types';
import { SectionHeader } from '../components/ui';

const QUICK_PROMPTS = [
  'Summarize my last 10 inspections',
  'Which defect is most frequent and what are my analytics?',
  'Explain needle mark and missing yarn causes from the knowledge base',
  'Show active model performance metrics and limitations',
  'Generate a PDF report for my latest inspection',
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
        if (t.startsWith('### ')) {
          return <h4 key={idx} className="pt-1 text-sm font-bold text-cyan-300">{renderInlineMarkdown(t.slice(4))}</h4>;
        }
        if (t.startsWith('> ')) {
          return <p key={idx} className="border-l-2 border-cyan-500/50 pl-3 text-xs italic text-slate-400">{renderInlineMarkdown(t.slice(2))}</p>;
        }
        if (t.startsWith('- ')) {
          return (
            <div key={idx} className="flex items-start gap-2 text-xs leading-relaxed text-slate-200">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
              <span>{renderInlineMarkdown(t.slice(2))}</span>
            </div>
          );
        }
        return <p key={idx} className="text-sm leading-relaxed">{renderInlineMarkdown(t)}</p>;
      })}
    </div>
  );
}

function ToolTraceAccordion({ traces }: { traces: AgentMessage['tool_calls'] }) {
  const [open, setOpen] = useState(false);
  if (!traces || traces.length === 0) return null;
  return (
    <div className="mt-3 rounded-xl border border-cyan-500/25 bg-[#060C1A]/90">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2 text-xs font-medium text-cyan-300"
      >
        <span className="flex items-center gap-2">
          <Wrench className="h-3.5 w-3.5" />
          Executed {traces.length} live tool{traces.length > 1 ? 's' : ''}:{' '}
          <span className="font-mono text-cyan-200">{traces.map((t) => t.tool).join(', ')}</span>
        </span>
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
      </button>
      {open && (
        <div className="space-y-2 border-t border-slate-800 p-3 text-xs">
          {traces.map((t, idx) => (
            <div key={idx} className="rounded-lg border border-slate-800 bg-[#040814] p-2.5">
              <div className="flex items-center justify-between">
                <span className="font-mono font-semibold text-cyan-300">{t.tool}</span>
                <span className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${t.status === 'ok' ? 'bg-emerald-500/15 text-emerald-300' : 'bg-rose-500/15 text-rose-300'}`}>
                  {t.status.toUpperCase()}
                </span>
              </div>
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

  const activeConv: AgentConversation | undefined = convs?.find((c) => c.id === activeId);
  const messages = activeConv ? activeConv.messages : localMessages;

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

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <SectionHeader
        title="Textile Style Guide — Agentic AI Assistant"
        subtitle="Tool-calling quality assistant wired to live YOLO11 inference, inspection analytics, PDF reporting, and FAISS RAG citations."
        action={
          info && (
            <span className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 font-mono text-xs text-cyan-300">
              Mode: {info.provider.provider} · {info.tools.length} Tools · {info.knowledge_chunks_indexed} RAG Chunks
            </span>
          )
        }
      />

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
            </div>
          )}
        </div>

        {/* Chat Workspace */}
        <div className="tg-panel flex flex-col overflow-hidden lg:col-span-9">
          <div className="flex-1 space-y-4 overflow-y-auto p-5">
            {messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center py-8 text-center">
                <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-400/20 to-blue-600/20 text-cyan-400 ring-1 ring-cyan-500/30">
                  <Bot className="h-7 w-7" />
                </div>
                <h3 className="text-lg font-bold text-white">Ask Textile Style Guide</h3>
                <p className="mt-1.5 max-w-lg text-xs text-slate-400">
                  Attach a fabric photo to trigger live YOLO11 inspection, query your database history &amp; analytics,
                  generate PDF reports, or search the FAISS textile quality knowledge base with source citations.
                </p>
                <div className="mt-6 flex max-w-2xl flex-wrap justify-center gap-2">
                  {QUICK_PROMPTS.map((qp) => (
                    <button
                      key={qp}
                      type="button"
                      onClick={() => sendMessage(qp)}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#070D1D] px-3 py-2 text-xs text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
                    >
                      <Sparkles className="h-3.5 w-3.5 text-cyan-400" /> {qp}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((m) => (
                <div key={m.id} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3.5 text-sm leading-relaxed ${
                      m.role === 'user'
                        ? 'bg-gradient-to-r from-cyan-600 to-blue-600 text-white'
                        : 'border border-slate-800 bg-[#070D1D] text-slate-200'
                    }`}
                  >
                    {m.role === 'assistant' ? <FormattedReply content={m.content} /> : <div className="whitespace-pre-wrap">{m.content}</div>}
                    {m.role === 'assistant' && <ToolTraceAccordion traces={m.tool_calls} />}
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
                <div className="rounded-2xl border border-cyan-500/30 bg-[#070D1D] px-4 py-3 text-xs text-cyan-300">
                  Orchestrating live tools &amp; querying RAG index…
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
                <span>Attached for live inspection: {attachedFile.name}</span>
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
                title="Attach fabric image to inspect via agent"
              >
                <ImagePlus className="h-4 w-4 text-cyan-400" />
              </button>
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about detected defects, history, analytics, model limits, or attach an image..."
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
