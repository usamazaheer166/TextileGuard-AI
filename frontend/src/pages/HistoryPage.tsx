import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { Bot, Download, FileText, History as HistoryIcon, Search, Trash2 } from 'lucide-react';
import { api, downloadAuthedFile } from '../api/client';
import { AuthedImage, DecisionBadge, DefectBadge, EmptyState, formatDateTime, SectionHeader } from '../components/ui';

export function HistoryPage() {
  const qc = useQueryClient();
  const [search, setSearch] = useState('');
  const [defectClass, setDefectClass] = useState('');
  const [decision, setDecision] = useState('');
  const [page, setPage] = useState(1);

  const { data, isLoading } = useQuery({
    queryKey: ['inspections', search, defectClass, decision, page],
    queryFn: () =>
      api.listInspections({
        search: search || undefined,
        defect_class: defectClass || undefined,
        decision: decision || undefined,
        page,
        page_size: 12,
      }),
  });

  const handleDelete = async (id: string) => {
    if (!confirm('Delete this inspection permanently?')) return;
    await api.deleteInspection(id);
    qc.invalidateQueries({ queryKey: ['inspections'] });
    qc.invalidateQueries({ queryKey: ['summary'] });
  };

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="Inspection History & Audit Trail"
        subtitle="Search, filter, review annotated images, download PDF certificates, or launch Textile Style Guide explanations."
        action={
          <button onClick={() => downloadAuthedFile('/api/v1/reports/history.csv', 'textileguard-history.csv')} className="tg-btn-secondary">
            <Download className="h-4 w-4 text-cyan-400" /> Export History CSV
          </button>
        }
      />

      {/* Filter Bar */}
      <div className="tg-panel grid gap-3 p-4 md:grid-cols-12">
        <div className="relative md:col-span-5">
          <Search className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-slate-500" />
          <input
            value={search}
            onChange={(e) => { setSearch(e.target.value); setPage(1); }}
            placeholder="Filter by filename..."
            className="tg-input !pl-10"
          />
        </div>
        <div className="md:col-span-4">
          <select value={defectClass} onChange={(e) => { setDefectClass(e.target.value); setPage(1); }} className="tg-input">
            <option value="">All Defect Classes</option>
            <option value="needle_mark">Needle Mark</option>
            <option value="hole">Hole</option>
            <option value="missing_yarn">Missing Yarn</option>
            <option value="stain">Stain</option>
          </select>
        </div>
        <div className="md:col-span-3">
          <select value={decision} onChange={(e) => { setDecision(e.target.value); setPage(1); }} className="tg-input">
            <option value="">All Decisions</option>
            <option value="pass">Pass</option>
            <option value="review">Review</option>
            <option value="reject">Reject</option>
          </select>
        </div>
      </div>

      {/* Results Table */}
      {isLoading ? (
        <div className="tg-panel p-10 text-center text-sm text-slate-400">Loading inspection history…</div>
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          icon={<HistoryIcon className="h-5 w-5" />}
          title="No inspections match your filters"
          description="Try clearing search filters or run a new fabric inspection."
          action={<Link to="/inspect" className="tg-btn-primary text-xs">Inspect Fabric Sample</Link>}
        />
      ) : (
        <div className="tg-panel overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-[#070D1D] text-slate-400">
                <tr>
                  <th className="px-4 py-3">Preview</th>
                  <th className="px-4 py-3">Sample &amp; Timestamp</th>
                  <th className="px-4 py-3">Defects</th>
                  <th className="px-4 py-3">Decision</th>
                  <th className="px-4 py-3">Latency</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.items.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3">
                      <AuthedImage
                        src={item.image_urls.thumbnail || item.image_urls.annotated}
                        alt={item.original_filename}
                        className="h-12 w-16 rounded-lg border border-slate-700 object-cover"
                      />
                    </td>
                    <td className="px-4 py-3">
                      <p className="font-semibold text-slate-100">{item.original_filename}</p>
                      <p className="mt-0.5 text-[11px] text-slate-400">
                        {formatDateTime(item.created_at)} · <span className="font-mono">{item.id.slice(0, 8)}</span>
                      </p>
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-1.5">
                        {Object.entries(item.class_counts).length > 0 ? (
                          Object.entries(item.class_counts).map(([k, v]) => <DefectBadge key={k} name={k} count={v} />)
                        ) : (
                          <span className="text-emerald-400">0 defects</span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <DecisionBadge decision={item.decision.effective_decision} overridden={Boolean(item.decision.override)} />
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-400">{item.inference_ms?.toFixed(0) ?? '—'} ms</td>
                    <td className="px-4 py-3">
                      <div className="flex items-center justify-end gap-1.5">
                        <Link to={`/assistant?inspection=${item.id}`} className="rounded-lg border border-slate-700 p-2 text-cyan-300 hover:border-cyan-500" title="Explain with AI Agent">
                          <Bot className="h-3.5 w-3.5" />
                        </Link>
                        <button
                          onClick={() => downloadAuthedFile(`/api/v1/inspections/${item.id}/report.pdf`, `inspection-${item.id}.pdf`)}
                          className="rounded-lg border border-slate-700 p-2 text-slate-300 hover:border-cyan-500 hover:text-white"
                          title="Download PDF Report"
                        >
                          <FileText className="h-3.5 w-3.5" />
                        </button>
                        <button
                          onClick={() => handleDelete(item.id)}
                          className="rounded-lg border border-rose-500/30 p-2 text-rose-300 hover:bg-rose-500/15"
                          title="Delete Inspection"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between border-t border-slate-800 px-4 py-3 text-xs text-slate-400">
            <span>
              Showing page <strong className="text-white">{page}</strong> of <strong className="text-white">{totalPages}</strong> ({data.total} total)
            </span>
            <div className="flex gap-2">
              <button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="tg-btn-secondary py-1.5 text-xs">
                Previous
              </button>
              <button disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)} className="tg-btn-secondary py-1.5 text-xs">
                Next
              </button>
            </div>
          </div>
        </div>
      )}
    </motion.div>
  );
}
