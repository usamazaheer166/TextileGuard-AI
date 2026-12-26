import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import {
  BarChart3,
  BookOpen,
  Bot,
  Cpu,
  FileText,
  History,
  Layers,
  LayoutDashboard,
  Palette,
  ScanSearch,
  Search,
  Settings,
  Users,
  X,
} from 'lucide-react';
import { THEMES, useTheme } from '../lib/theme';
import { useAuth } from '../lib/auth';

export function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const nav = useNavigate();
  const { setTheme, theme } = useTheme();
  const { user } = useAuth();
  const [q, setQ] = useState('');

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (open) onClose();
      } else if (e.key === 'Escape' && open) {
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const actions = [
    { group: 'Navigate', label: 'Overview Dashboard', hint: 'KPIs & Live Telemetry', icon: LayoutDashboard, run: () => nav('/') },
    { group: 'Navigate', label: 'Fabric Inspection Studio', hint: 'Upload, SAHI Tiled Mode & Zoom', icon: ScanSearch, run: () => nav('/inspect') },
    { group: 'Navigate', label: 'Batch Processing', hint: 'Multi-image upload & Excel export', icon: Layers, run: () => nav('/batch') },
    { group: 'Navigate', label: 'Inspection History', hint: 'Search & audit saved inspections', icon: History, run: () => nav('/history') },
    { group: 'Navigate', label: 'Analytics & ML Benchmarks', hint: 'HOG+SVM vs YOLO11 & SAHI', icon: BarChart3, run: () => nav('/analytics') },
    { group: 'Navigate', label: 'Textile Style Guide AI', hint: '8-Tool Agent & FAISS RAG Chat', icon: Bot, run: () => nav('/assistant') },
    { group: 'Navigate', label: 'Inspection Reports', hint: 'PDF & CSV exports', icon: FileText, run: () => nav('/reports') },
    { group: 'Navigate', label: 'Model Information', hint: 'ONNX SHA-256 & FabriD V5 Audit', icon: Cpu, run: () => nav('/model') },
    { group: 'Navigate', label: 'Knowledge Base (FAISS)', hint: 'Ingest PDF/MD & semantic search', icon: BookOpen, run: () => nav('/knowledge') },
    { group: 'Navigate', label: 'Quality Decision Settings', hint: 'Edit Pass / Review / Reject rules', icon: Settings, run: () => nav('/settings') },
    ...(user?.role === 'admin'
      ? [{ group: 'Navigate', label: 'User Management & Audit', hint: 'Admin accounts & security log', icon: Users, run: () => nav('/users') }]
      : []),
    ...THEMES.map((t) => ({
      group: 'Switch Theme',
      label: `Theme: ${t.name}`,
      hint: `${t.tagline}${theme === t.id ? ' (Active)' : ''}`,
      icon: Palette,
      run: () => setTheme(t.id),
    })),
  ];

  const filtered = actions.filter(
    (a) => a.label.toLowerCase().includes(q.toLowerCase()) || a.hint.toLowerCase().includes(q.toLowerCase()) || a.group.toLowerCase().includes(q.toLowerCase())
  );

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 px-4 pt-20 backdrop-blur-md"
          onClick={onClose}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: -12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: -12 }}
            onClick={(e) => e.stopPropagation()}
            className="tg-panel w-full max-w-xl overflow-hidden shadow-2xl"
          >
            <div className="flex items-center gap-3 border-b border-slate-800 px-4 py-3.5">
              <Search className="h-4 w-4 text-cyan-400" />
              <input
                autoFocus
                value={q}
                onChange={(e) => setQ(e.target.value)}
                placeholder="Jump to page, switch high-level theme, or launch AI tool..."
                className="flex-1 bg-transparent text-sm text-white placeholder-slate-500 outline-none"
              />
              <button onClick={onClose} className="rounded-lg p-1 text-slate-400 hover:text-white">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="max-h-96 overflow-y-auto p-2">
              {filtered.map((item, idx) => {
                const Icon = item.icon;
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      item.run();
                      setQ('');
                      onClose();
                    }}
                    className="flex w-full items-center justify-between rounded-xl px-3.5 py-2.5 text-left text-sm transition hover:bg-cyan-500/10"
                  >
                    <span className="flex items-center gap-3">
                      <Icon className="h-4 w-4 text-cyan-400" />
                      <span className="font-medium text-white">{item.label}</span>
                    </span>
                    <span className="text-xs text-slate-400">{item.hint}</span>
                  </button>
                );
              })}
              {filtered.length === 0 && <p className="py-8 text-center text-xs text-slate-500">No matching commands found.</p>}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
