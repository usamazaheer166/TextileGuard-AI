import React, { useEffect, useState } from 'react';
import { fetchAuthedImageUrl } from '../api/client';
import { clsx } from 'clsx';

export const CLASS_STYLES: Record<string, { label: string; color: string; bg: string; border: string }> = {
  needle_mark: { label: 'Needle Mark', color: '#22D3EE', bg: 'bg-cyan-500/15 text-cyan-300', border: 'border-cyan-500/40' },
  hole: { label: 'Hole', color: '#F43F5E', bg: 'bg-rose-500/15 text-rose-300', border: 'border-rose-500/40' },
  missing_yarn: { label: 'Missing Yarn', color: '#FBBF24', bg: 'bg-amber-500/15 text-amber-300', border: 'border-amber-500/40' },
  stain: { label: 'Stain', color: '#A78BFA', bg: 'bg-violet-500/15 text-violet-300', border: 'border-violet-500/40' },
};

export function prettyClass(name: string) {
  return CLASS_STYLES[name]?.label || name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

export function DecisionBadge({ decision, overridden = false }: { decision: string; overridden?: boolean }) {
  const d = decision.toLowerCase();
  const cls =
    d === 'pass'
      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
      : d === 'reject'
      ? 'bg-rose-500/15 text-rose-300 border-rose-500/40'
      : 'bg-amber-500/15 text-amber-300 border-amber-500/40';
  return (
    <span className={clsx('inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide', cls)}>
      <span className={clsx('h-1.5 w-1.5 rounded-full', d === 'pass' ? 'bg-emerald-400' : d === 'reject' ? 'bg-rose-400' : 'bg-amber-400')} />
      {d}
      {overridden && <span className="text-[10px] opacity-80">(OVR)</span>}
    </span>
  );
}

export function DefectBadge({ name, count }: { name: string; count?: number }) {
  const st = CLASS_STYLES[name] || { label: prettyClass(name), bg: 'bg-slate-700/40 text-slate-200', border: 'border-slate-600' };
  return (
    <span className={clsx('inline-flex items-center gap-1.5 rounded-lg border px-2 py-0.5 text-xs font-medium', st.bg, st.border)}>
      {st.label}
      {count !== undefined && <span className="font-mono font-semibold">{count}</span>}
    </span>
  );
}

export function StatCard({
  title,
  value,
  sub,
  icon,
  accent = 'cyan',
}: {
  title: string;
  value: string | number;
  sub?: string;
  icon: React.ReactNode;
  accent?: 'cyan' | 'emerald' | 'amber' | 'rose' | 'indigo';
}) {
  const accentMap = {
    cyan: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/25',
    emerald: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/25',
    amber: 'text-amber-400 bg-amber-500/10 border-amber-500/25',
    rose: 'text-rose-400 bg-rose-500/10 border-rose-500/25',
    indigo: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/25',
  };
  return (
    <div className="tg-panel-hover p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
          <p className="mt-2 font-mono text-2xl font-bold tracking-tight text-white">{value}</p>
          {sub && <p className="mt-1 text-xs text-slate-400">{sub}</p>}
        </div>
        <div className={clsx('flex h-10 w-10 items-center justify-center rounded-xl border', accentMap[accent])}>{icon}</div>
      </div>
    </div>
  );
}

export function SectionHeader({ title, subtitle, action }: { title: string; subtitle?: string; action?: React.ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-slate-400">{subtitle}</p>}
      </div>
      {action && <div className="flex items-center gap-2.5">{action}</div>}
    </div>
  );
}

export function EmptyState({ icon, title, description, action }: { icon: React.ReactNode; title: string; description: string; action?: React.ReactNode }) {
  return (
    <div className="tg-panel flex flex-col items-center justify-center px-6 py-14 text-center">
      <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-slate-700/80 bg-slate-900/90 text-cyan-400">{icon}</div>
      <h3 className="text-base font-semibold text-white">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm text-slate-400">{description}</p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function AuthedImage({ src, alt, className }: { src?: string; alt: string; className?: string }) {
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!src) return;
    let active = true;
    let url: string | null = null;
    fetchAuthedImageUrl(src)
      .then((u) => {
        url = u;
        if (active) setBlobUrl(u);
      })
      .catch(() => {
        if (active) setBlobUrl(null);
      });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [src]);

  if (!blobUrl) {
    return <div className={clsx('flex items-center justify-center bg-slate-900/80 text-xs text-slate-500', className)}>Loading…</div>;
  }
  return <img src={blobUrl} alt={alt} className={className} />;
}

export function formatDateTime(iso: string) {
  try {
    return new Date(iso).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
  } catch {
    return iso;
  }
}
