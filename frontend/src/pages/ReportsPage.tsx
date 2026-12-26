import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { Download, FileSpreadsheet, FileText } from 'lucide-react';
import { api, downloadAuthedFile } from '../api/client';
import { EmptyState, formatDateTime, SectionHeader } from '../components/ui';

export function ReportsPage() {
  const { data: logs, refetch } = useQuery({ queryKey: ['report-log'], queryFn: api.reportLog });

  const downloadSummaryPdf = async () => {
    await downloadAuthedFile('/api/v1/reports/summary.pdf', 'textileguard-summary.pdf');
    refetch();
  };

  const downloadHistoryCsv = async () => {
    await downloadAuthedFile('/api/v1/reports/history.csv', 'textileguard-history.csv');
    refetch();
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="Inspection Reports & Exports"
        subtitle="Generate branded PDF quality summaries, CSV defect datasets, and track generated audit reports."
      />

      <div className="grid gap-4 md:grid-cols-2">
        <div className="tg-panel-hover flex items-center justify-between gap-4 p-6">
          <div>
            <h2 className="text-base font-bold text-white">Executive Quality Summary (PDF)</h2>
            <p className="mt-1 text-xs text-slate-400">
              Includes saved inspection totals, Pass/Review/Reject breakdown, defect distributions, daily trend, and active model disclaimer.
            </p>
          </div>
          <button onClick={downloadSummaryPdf} className="tg-btn-primary shrink-0">
            <FileText className="h-4 w-4" /> Generate PDF
          </button>
        </div>

        <div className="tg-panel-hover flex items-center justify-between gap-4 p-6">
          <div>
            <h2 className="text-base font-bold text-white">Full Inspection Dataset (CSV)</h2>
            <p className="mt-1 text-xs text-slate-400">
              Excel-safe UTF-8 CSV with bounding boxes, per-detection scores, severity scores, and manual override records.
            </p>
          </div>
          <button onClick={downloadHistoryCsv} className="tg-btn-secondary shrink-0">
            <FileSpreadsheet className="h-4 w-4 text-cyan-400" /> Export CSV
          </button>
        </div>
      </div>

      <div className="tg-panel overflow-hidden">
        <div className="border-b border-slate-800 px-5 py-4">
          <h3 className="text-sm font-semibold text-white">Generated Reports Audit Log</h3>
        </div>
        {!logs || logs.length === 0 ? (
          <div className="p-6">
            <EmptyState
              icon={<FileText className="h-5 w-5" />}
              title="No reports exported yet"
              description="Click Generate PDF or Export CSV above, or export any single inspection or batch run."
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#070D1D] text-slate-400">
                <tr>
                  <th className="px-5 py-3">Report Type</th>
                  <th className="px-5 py-3">Format</th>
                  <th className="px-5 py-3">Rows</th>
                  <th className="px-5 py-3">Generated At</th>
                  <th className="px-5 py-3 text-right">Download</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {logs.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-800/30">
                    <td className="px-5 py-3 font-medium capitalize text-white">{r.type}</td>
                    <td className="px-5 py-3 font-mono uppercase text-cyan-300">{r.format}</td>
                    <td className="px-5 py-3 font-mono text-slate-300">{r.rows}</td>
                    <td className="px-5 py-3 text-slate-400">{formatDateTime(r.created_at)}</td>
                    <td className="px-5 py-3 text-right">
                      {r.inspection_id ? (
                        <button
                          onClick={() =>
                            downloadAuthedFile(
                              `/api/v1/inspections/${r.inspection_id}/report.${r.format}`,
                              `inspection-${r.inspection_id}.${r.format}`
                            )
                          }
                          className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300"
                        >
                          <Download className="h-3.5 w-3.5" /> Re-download
                        </button>
                      ) : r.batch_job_id ? (
                        <button
                          onClick={() =>
                            downloadAuthedFile(
                              `/api/v1/inspections/batches/${r.batch_job_id}/export.${r.format}`,
                              `batch-${r.batch_job_id}.${r.format}`
                            )
                          }
                          className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300"
                        >
                          <Download className="h-3.5 w-3.5" /> Re-download
                        </button>
                      ) : (
                        <button
                          onClick={r.format === 'pdf' ? downloadSummaryPdf : downloadHistoryCsv}
                          className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300"
                        >
                          <Download className="h-3.5 w-3.5" /> Regenerate
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </motion.div>
  );
}
