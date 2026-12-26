import React, { useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { BookOpen, FileUp, Search, ShieldCheck, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import { formatDateTime, SectionHeader } from '../components/ui';

export function KnowledgeBasePage() {
  const qc = useQueryClient();
  const fileRef = useRef<HTMLInputElement>(null);
  const { data: docs } = useQuery({ queryKey: ['knowledge-docs'], queryFn: api.listKnowledge });

  const [uploading, setUploading] = useState(false);
  const [uploadErr, setUploadErr] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [hits, setHits] = useState<Array<{ chunk_id: string; source: string; section: string; score: number; excerpt: string }>>([]);
  const [searching, setSearching] = useState(false);

  const handleUpload = async (file: File | null) => {
    if (!file) return;
    setUploading(true);
    setUploadErr(null);
    try {
      await api.uploadKnowledge(file);
      qc.invalidateQueries({ queryKey: ['knowledge-docs'] });
      qc.invalidateQueries({ queryKey: ['agent-info'] });
    } catch (err: any) {
      setUploadErr(err?.message || 'Document ingestion failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm('Remove this document and rebuild the FAISS index?')) return;
    await api.deleteKnowledge(id);
    qc.invalidateQueries({ queryKey: ['knowledge-docs'] });
    qc.invalidateQueries({ queryKey: ['agent-info'] });
  };

  const runSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    try {
      const res = await api.searchKnowledge(query.trim());
      setHits(res.hits);
    } finally {
      setSearching(false);
    }
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="Textile Knowledge Base (FAISS RAG)"
        subtitle="Ingest PDF, TXT, or Markdown SOPs and defect guides. Documents are sanitized against prompt injection, chunked, and indexed in FAISS."
        action={
          <>
            <input ref={fileRef} type="file" accept=".pdf,.txt,.md,.markdown" className="hidden" onChange={(e) => handleUpload(e.target.files?.[0] || null)} />
            <button onClick={() => fileRef.current?.click()} disabled={uploading} className="tg-btn-primary">
              <FileUp className="h-4 w-4" /> {uploading ? 'Indexing…' : 'Upload Document (PDF/MD/TXT)'}
            </button>
          </>
        }
      />

      {uploadErr && <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{uploadErr}</div>}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Indexed Documents */}
        <div className="tg-panel overflow-hidden lg:col-span-7">
          <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
              <BookOpen className="h-4 w-4 text-cyan-400" /> Indexed Knowledge Documents ({docs?.length ?? 0})
            </h2>
            <span className="inline-flex items-center gap-1 text-xs text-emerald-400">
              <ShieldCheck className="h-3.5 w-3.5" /> Injection Guard Active
            </span>
          </div>
          <div className="divide-y divide-slate-800/80">
            {(docs || []).map((d) => (
              <div key={d.id} className="flex items-center justify-between gap-3 px-5 py-4">
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-white">{d.title}</p>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                    {d.filename} · {(d.size_bytes / 1024).toFixed(1)} KB · <span className="text-cyan-300">{d.chunk_count} chunks</span> · {formatDateTime(d.created_at)}
                  </p>
                </div>
                <button onClick={() => handleDelete(d.id)} className="rounded-lg border border-rose-500/30 p-2 text-rose-300 hover:bg-rose-500/15">
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* Live FAISS Semantic Search Tester */}
        <div className="tg-panel p-5 lg:col-span-5">
          <h2 className="text-sm font-semibold text-white">Live FAISS Similarity Search</h2>
          <p className="mt-1 text-xs text-slate-400">Verify retrieval relevance and source citations used by Textile Style Guide.</p>
          <form onSubmit={runSearch} className="mt-4 flex gap-2">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. What causes needle marks or holes?"
              className="tg-input flex-1 text-xs"
            />
            <button type="submit" disabled={searching} className="tg-btn-primary px-3.5 py-2 text-xs">
              <Search className="h-4 w-4" /> Search
            </button>
          </form>

          <div className="mt-4 space-y-3">
            {hits.map((h) => (
              <div key={h.chunk_id} className="rounded-xl border border-slate-800 bg-[#070D1D] p-3.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-cyan-300">{h.source}</span>
                  <span className="rounded bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
                    score {h.score.toFixed(2)}
                  </span>
                </div>
                <p className="mt-1 font-medium text-slate-200">{h.section}</p>
                <p className="mt-1.5 leading-relaxed text-slate-400">{h.excerpt.slice(0, 260)}…</p>
              </div>
            ))}
            {hits.length === 0 && (
              <p className="rounded-xl border border-dashed border-slate-800 p-6 text-center text-xs text-slate-500">
                Enter a textile quality query to inspect retrieved FAISS chunks.
              </p>
            )}
          </div>
        </div>
      </div>
    </motion.div>
  );
}
