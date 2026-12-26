import React from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Bot,
  CheckCircle2,
  Cpu,
  Gauge,
  Layers,
  ScanSearch,
  Sparkles,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import { CLASS_STYLES, DecisionBadge, EmptyState, formatDateTime, prettyClass, SectionHeader, StatCard } from '../components/ui';

export function DashboardPage() {
  const { data: stats, isLoading } = useQuery({ queryKey: ['summary'], queryFn: api.summary });
  const { data: recent } = useQuery({ queryKey: ['recent-inspections'], queryFn: () => api.listInspections({ page: 1, page_size: 6 }) });
  const { data: model } = useQuery({ queryKey: ['model-info'], queryFn: api.modelInfo });

  const decPie = [
    { name: 'Pass', value: stats?.decision_distribution?.pass || 0, color: '#10B981' },
    { name: 'Review', value: stats?.decision_distribution?.review || 0, color: '#F59E0B' },
    { name: 'Reject', value: stats?.decision_distribution?.reject || 0, color: '#F43F5E' },
  ].filter((d) => d.value > 0);

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      {/* Executive AI Hero Banner */}
      <div className="tg-panel relative overflow-hidden p-6 sm:p-7">
        <div
          className="pointer-events-none absolute -right-16 -top-16 h-56 w-56 rounded-full opacity-25 blur-3xl"
          style={{ background: 'linear-gradient(135deg, var(--tg-accent), var(--tg-accent-2))' }}
        />
        <div className="relative flex flex-wrap items-center justify-between gap-5">
          <div className="max-w-2xl">
            <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 font-mono text-[11px] font-semibold text-cyan-300">
              <Sparkles className="h-3.5 w-3.5" />
              LIVE VISION ENGINE · {model?.name?.toUpperCase() || 'YOLO11N'} ONNX + SAHI TILED FUSION
            </div>
            <h1 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
              Quality Operations Command Center
            </h1>
            <p className="mt-1.5 text-sm text-slate-400">
              Real-time textile defect localization, Pass/Review/Reject decision audit, and 8-tool agentic RAG intelligence backed by your live SQLite/PostgreSQL database.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <Link to="/assistant" className="tg-btn-secondary">
              <Bot className="h-4 w-4 text-cyan-400" />
              Textile Style Guide
            </Link>
            <Link to="/batch" className="tg-btn-secondary">
              <Layers className="h-4 w-4 text-cyan-400" />
              Batch Run
            </Link>
            <Link to="/inspect" className="tg-btn-primary">
              <ScanSearch className="h-4 w-4" />
              Launch Fabric Studio
            </Link>
          </div>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Total Inspections"
          value={isLoading ? '—' : stats?.inspections ?? 0}
          sub={`${stats?.batch_jobs ?? 0} batch jobs · ${stats?.inspections_without_defects ?? 0} clean`}
          icon={<CheckCircle2 className="h-5 w-5" />}
          accent="cyan"
        />
        <StatCard
          title="Total Defects Flagged"
          value={isLoading ? '—' : stats?.defects_detected ?? 0}
          sub={`${stats?.defect_rate_pct ?? 0}% of inspected samples flagged`}
          icon={<AlertTriangle className="h-5 w-5" />}
          accent="amber"
        />
        <StatCard
          title="Avg Inference Speed"
          value={stats?.average_inference_ms ? `${stats.average_inference_ms} ms` : 'Ready'}
          sub={`${model?.backend || 'onnxruntime'} · ${model?.input_size || 640}px`}
          icon={<Gauge className="h-5 w-5" />}
          accent="emerald"
        />
        <StatCard
          title="Active Model mAP@0.5"
          value={model?.test_metrics?.map50 ? `${(model.test_metrics.map50 * 100).toFixed(1)}%` : 'Loaded'}
          sub={`${model?.name || 'yolo11n'} · ${model?.classes?.length || 4} defect classes`}
          icon={<Cpu className="h-5 w-5" />}
          accent="indigo"
        />
      </div>

      {/* Main Charts Grid */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Trend Area Chart */}
        <div className="tg-panel p-6 lg:col-span-8">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">Inspection &amp; Defect Activity Trend</h2>
              <p className="text-xs text-slate-400">Daily saved fabric inspections vs. detected defect boxes</p>
            </div>
            <span className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 font-mono text-xs text-cyan-300">
              Live DB Data
            </span>
          </div>
          {stats?.trend && stats.trend.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={stats.trend}>
                  <defs>
                    <linearGradient id="cyanGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#06B6D4" stopOpacity={0.4} />
                      <stop offset="95%" stopColor="#06B6D4" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="roseGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#F43F5E" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#F43F5E" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="date" stroke="#64748B" fontSize={11} />
                  <YAxis stroke="#64748B" fontSize={11} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B1325', border: '1px solid #1E293B', borderRadius: 12 }} />
                  <Area type="monotone" dataKey="inspections" name="Inspections" stroke="#22D3EE" fill="url(#cyanGrad)" strokeWidth={2} />
                  <Area type="monotone" dataKey="defects" name="Defects" stroke="#F43F5E" fill="url(#roseGrad)" strokeWidth={2} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 text-center">
              <Activity className="mb-2 h-6 w-6 text-cyan-400/70" />
              <p className="text-sm font-medium text-slate-300">No inspection trend data yet</p>
              <p className="mt-1 text-xs text-slate-500">Run your first fabric inspection to populate live charts.</p>
            </div>
          )}
        </div>

        {/* Quality Decisions Pie */}
        <div className="tg-panel p-6 lg:col-span-4">
          <h2 className="text-base font-semibold text-white">Quality Decision Split</h2>
          <p className="text-xs text-slate-400">Pass / Review / Reject recommendations</p>
          {decPie.length > 0 ? (
            <>
              <div className="mt-2 h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={decPie} dataKey="value" nameKey="name" innerRadius={50} outerRadius={78} paddingAngle={4}>
                      {decPie.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={{ backgroundColor: '#0B1325', border: '1px solid #1E293B', borderRadius: 12 }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="grid grid-cols-3 gap-2 text-center">
                {[
                  { label: 'Pass', val: stats?.decision_distribution?.pass || 0, cls: 'text-emerald-400' },
                  { label: 'Review', val: stats?.decision_distribution?.review || 0, cls: 'text-amber-400' },
                  { label: 'Reject', val: stats?.decision_distribution?.reject || 0, cls: 'text-rose-400' },
                ].map((x) => (
                  <div key={x.label} className="rounded-xl border border-slate-800 bg-[#070D1D] py-2">
                    <p className="text-[11px] uppercase text-slate-400">{x.label}</p>
                    <p className={`font-mono text-lg font-bold ${x.cls}`}>{x.val}</p>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div className="mt-6 flex h-48 items-center justify-center rounded-xl border border-dashed border-slate-800 text-xs text-slate-500">
              Awaiting saved inspections
            </div>
          )}
        </div>
      </div>

      {/* Defect Distribution + Recent Inspections */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="tg-panel p-6 lg:col-span-5">
          <h2 className="text-base font-semibold text-white">Defect Class Distribution</h2>
          <p className="mb-4 text-xs text-slate-400">Counts across saved inspections</p>
          {stats?.defect_distribution && stats.defect_distribution.length > 0 ? (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.defect_distribution.map((d) => ({ ...d, label: prettyClass(d.class_name) }))} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis type="number" stroke="#64748B" fontSize={11} allowDecimals={false} />
                  <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={11} width={96} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B1325', border: '1px solid #1E293B', borderRadius: 12 }} />
                  <Bar dataKey="count" name="Detections" radius={[0, 8, 8, 0]}>
                    {stats.defect_distribution.map((d) => (
                      <Cell key={d.class_name} fill={CLASS_STYLES[d.class_name]?.color || '#06B6D4'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-60 items-center justify-center rounded-xl border border-dashed border-slate-800 text-xs text-slate-500">
              No defects recorded yet
            </div>
          )}
        </div>

        <div className="tg-panel p-6 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">Recent Fabric Inspections</h2>
              <p className="text-xs text-slate-400">Latest real-time runs persisted to the database</p>
            </div>
            <Link to="/history" className="inline-flex items-center gap-1 text-xs font-medium text-cyan-400 hover:text-cyan-300">
              View All <ArrowUpRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {recent?.items && recent.items.length > 0 ? (
            <div className="divide-y divide-slate-800/80">
              {recent.items.map((item) => (
                <div key={item.id} className="flex flex-wrap items-center justify-between gap-3 py-3">
                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium text-slate-100">{item.original_filename}</p>
                    <p className="text-xs text-slate-400">
                      {formatDateTime(item.created_at)} · <span className="font-mono">{item.detection_count}</span> defects ·{' '}
                      <span className="font-mono">{item.inference_ms?.toFixed(0) ?? '—'} ms</span>
                    </p>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <DecisionBadge decision={item.decision.effective_decision} overridden={Boolean(item.decision.override)} />
                    <Link to={`/assistant?inspection=${item.id}`} className="rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-cyan-300 hover:border-cyan-500">
                      Explain
                    </Link>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              icon={<Sparkles className="h-5 w-5" />}
              title="Ready for your first fabric inspection"
              description="Upload a single fabric sample or run a multi-image batch to populate live telemetry."
              action={
                <div className="flex gap-2">
                  <Link to="/inspect" className="tg-btn-primary text-xs">
                    <ScanSearch className="h-4 w-4" /> Inspect Sample
                  </Link>
                  <Link to="/batch" className="tg-btn-secondary text-xs">
                    <Layers className="h-4 w-4" /> Batch Upload
                  </Link>
                </div>
              }
            />
          )}
        </div>
      </div>
    </motion.div>
  );
}
