import React, { useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { AlertCircle, CheckCircle2, FileSpreadsheet, Layers, Play, Trash2, UploadCloud } from 'lucide-react';
import { api, downloadAuthedFile } from '../api/client';
import type { BatchJob } from '../api/types';
import { DecisionBadge, DefectBadge, formatDateTime, SectionHeader } from '../components/ui';

export function BatchPage() {
  const qc = useQueryClient();
  const inputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [batchName, setBatchName] = useState('Production Roll Batch');
  const [conf, setConf] = useState(0.25);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeBatch, setActiveBatch] = useState<BatchJob | null>(null);

  const { data: batches } = useQuery({ queryKey: ['batches'], queryFn: api.listBatches });

  const addFiles = (list: FileList | null) => {
    if (!list) return;
    setFiles((prev) => [...prev, ...Array.from(list)].slice(0, 25));
  };

  const runBatch = async () => {
    if (files.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.inspectBatch(files, batchName, conf);
      setActiveBatch(res);
      setFiles([]);
      qc.invalidateQueries({ queryKey: ['batches'] });
      qc.invalidateQueries({ queryKey: ['summary'] });
    } catch (err: any) {
      setError(err?.message || 'Batch processing failed.');
    } finally {
      setBusy(false);
    }
  };

  const shown = activeBatch || batches?.[0] || null;

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="Batch Fabric Processing"
        subtitle="Upload up to 25 fabric images per run for automated defect detection, disposition counts, and Excel/CSV export."
      />

      {/* Upload Panel */}
      <div className="tg-panel p-6">
        <div className="grid gap-4 md:grid-cols-12">
          <div className="md:col-span-5">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">Batch Job Label</label>
            <input value={batchName} onChange={(e) => setBatchName(e.target.value)} className="tg-input" placeholder="Loom 4 Shift B" />
          </div>
          <div className="md:col-span-4">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">Confidence Threshold ({conf.toFixed(2)})</label>
            <input type="range" min={0.1} max={0.85} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} className="mt-2.5 w-full accent-cyan-400" />
          </div>
          <div className="flex items-end md:col-span-3">
            <button type="button" disabled={files.length === 0 || busy} onClick={runBatch} className="tg-btn-primary w-full">
              <Play className="h-4 w-4" /> {busy ? 'Processing Batch…' : `Run Batch (${files.length})`}
            </button>
          </div>
        </div>

        <input ref={inputRef} type="file" multiple accept="image/*" className="hidden" onChange={(e) => addFiles(e.target.files)} />
        <div
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            addFiles(e.dataTransfer.files);
          }}
          className="mt-5 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-800 bg-[#050A17]/80 px-6 py-8 text-center transition hover:border-cyan-500/60"
        >
          <UploadCloud className="mb-2 h-8 w-8 text-cyan-400" />
          <p className="text-sm font-semibold text-white">Drop multiple fabric images here or click to select</p>
          <p className="mt-1 text-xs text-slate-400">Up to 25 images per batch · Invalid files are isolated without stopping the batch.</p>
        </div>

        {files.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {files.map((f, idx) => (
              <span key={idx} className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200">
                {f.name}
                <button type="button" onClick={() => setFiles((prev) => prev.filter((_, i) => i !== idx))} className="text-slate-400 hover:text-rose-400">
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </span>
            ))}
          </div>
        )}

        {busy && (
          <div className="mt-4 overflow-hidden rounded-full bg-slate-800">
            <motion.div
              initial={{ x: '-100%' }}
              animate={{ x: '100%' }}
              transition={{ duration: 1.2, repeat: Infinity, ease: 'linear' }}
              className="h-2 w-1/2 rounded-full bg-gradient-to-r from-cyan-400 to-blue-500"
            />
          </div>
        )}
        {error && <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</div>}
      </div>

      {/* Active / Selected Batch Results */}
      {shown && (
        <div className="tg-panel p-6">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-4">
            <div>
              <h2 className="text-lg font-bold text-white">{shown.name}</h2>
              <p className="text-xs text-slate-400">
                Batch ID <span className="font-mono">{shown.id.slice(0, 8)}</span> · {formatDateTime(shown.created_at)}
              </p>
            </div>
            <div className="flex gap-2">
              <button
                onClick={() => downloadAuthedFile(`/api/v1/inspections/batches/${shown.id}/export.xlsx`, `batch-${shown.id}.xlsx`)}
                className="tg-btn-primary text-xs"
              >
                <FileSpreadsheet className="h-4 w-4" /> Export Excel (.xlsx)
              </button>
              <button
                onClick={() => downloadAuthedFile(`/api/v1/inspections/batches/${shown.id}/export.csv`, `batch-${shown.id}.csv`)}
                className="tg-btn-secondary text-xs"
              >
                Export CSV
              </button>
            </div>
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {[
              { label: 'Succeeded', val: `${shown.succeeded_files}/${shown.total_files}`, cls: 'text-cyan-300' },
              { label: 'Failed Files', val: shown.failed_files, cls: 'text-rose-400' },
              { label: 'Total Defects', val: shown.total_defects, cls: 'text-amber-300' },
              { label: 'Pass / Review', val: `${shown.decision_counts?.pass || 0} / ${shown.decision_counts?.review || 0}`, cls: 'text-emerald-400' },
              { label: 'Reject', val: shown.decision_counts?.reject || 0, cls: 'text-rose-400' },
            ].map((m) => (
              <div key={m.label} className="rounded-xl border border-slate-800 bg-[#070D1D] p-3.5">
                <p className="text-[11px] uppercase text-slate-400">{m.label}</p>
                <p className={`mt-1 font-mono text-xl font-bold ${m.cls}`}>{m.val}</p>
              </div>
            ))}
          </div>

          {shown.failures.length > 0 && (
            <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4">
              <p className="flex items-center gap-2 text-xs font-semibold text-rose-300">
                <AlertCircle className="h-4 w-4" /> Failed Images ({shown.failures.length})
              </p>
              <ul className="mt-2 space-y-1 text-xs text-rose-200">
                {shown.failures.map((f, i) => (
                  <li key={i}>• <strong>{f.filename}</strong>: {f.error}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="mt-5 overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#070D1D] text-slate-400">
                <tr>
                  <th className="px-4 py-3">Sample File</th>
                  <th className="px-4 py-3">Defects</th>
                  <th className="px-4 py-3">Classes</th>
                  <th className="px-4 py-3">Decision</th>
                  <th className="px-4 py-3">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {shown.items.map((it) => (
                  <tr key={it.id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-medium text-slate-100">{it.original_filename}</td>
                    <td className="px-4 py-3 font-mono text-cyan-300">{it.detection_count}</td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-1.5">
                        {Object.entries(it.class_counts).length > 0 ? (
                          Object.entries(it.class_counts).map(([k, v]) => <DefectBadge key={k} name={k} count={v} />)
                        ) : (
                          <span className="inline-flex items-center gap-1 text-emerald-400"><CheckCircle2 className="h-3.5 w-3.5" /> Clean</span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3"><DecisionBadge decision={it.decision.effective_decision} /></td>
                    <td className="px-4 py-3 font-mono text-slate-400">{it.inference_ms?.toFixed(0)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Past Batches Selector */}
      {batches && batches.length > 1 && (
        <div className="tg-panel p-5">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <Layers className="h-4 w-4 text-cyan-400" /> Previous Batch Jobs
          </h3>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {batches.map((b) => (
              <button
                key={b.id}
                type="button"
                onClick={() => setActiveBatch(b)}
                className={`rounded-xl border p-3.5 text-left transition ${
                  shown?.id === b.id ? 'border-cyan-500/60 bg-cyan-500/10' : 'border-slate-800 bg-[#070D1D] hover:border-slate-700'
                }`}
              >
                <p className="text-sm font-semibold text-white">{b.name}</p>
                <p className="mt-1 text-xs text-slate-400">
                  {formatDateTime(b.created_at)} · {b.succeeded_files}/{b.total_files} files · {b.total_defects} defects
                </p>
              </button>
            ))}
          </div>
        </div>
      )}
    </motion.div>
  );
}
