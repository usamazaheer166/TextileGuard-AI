import React, { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BookOpen,
  Bot,
  Command,
  Cpu,
  FileText,
  History,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Palette,
  ScanSearch,
  Settings,
  ShieldCheck,
  Users,
  X,
} from 'lucide-react';
import { clsx } from 'clsx';
import { useAuth } from '../lib/auth';
import { THEMES, useTheme } from '../lib/theme';
import { CommandPalette } from './CommandPalette';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/inspect', label: 'Fabric Studio', icon: ScanSearch, badge: 'PRO' },
  { to: '/batch', label: 'Batch Processing', icon: Layers },
  { to: '/history', label: 'Inspection History', icon: History },
  { to: '/analytics', label: 'Analytics & ML', icon: BarChart3 },
  { to: '/assistant', label: 'Textile Style Guide', icon: Bot, badge: 'AI' },
  { to: '/reports', label: 'Reports & Export', icon: FileText },
  { to: '/model', label: 'Model Information', icon: Cpu },
  { to: '/knowledge', label: 'Knowledge Base', icon: BookOpen },
  { to: '/settings', label: 'Settings', icon: Settings },
  { to: '/users', label: 'User Management', icon: Users, adminOnly: true },
];

export function AppLayout() {
  const { user, logout } = useAuth();
  const { theme, setTheme, meta } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [themeMenu, setThemeMenu] = useState(false);
  const loc = useLocation();

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, []);

  const visibleItems = NAV_ITEMS.filter((it) => !it.adminOnly || user?.role === 'admin');

  const sidebarContent = (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-3 border-b border-slate-800/80 px-5 py-5">
        <div
          className="flex h-10 w-10 items-center justify-center rounded-xl text-white shadow-lg"
          style={{ background: 'linear-gradient(135deg, var(--tg-accent), var(--tg-accent-2))' }}
        >
          <ShieldCheck className="h-5 w-5 stroke-[2.4]" />
        </div>
        <div>
          <div className="flex items-center gap-1.5">
            <span className="text-base font-bold tracking-tight text-white">TextileGuard</span>
            <span
              className="rounded px-1.5 py-0.5 font-mono text-[10px] font-bold"
              style={{ background: 'var(--tg-accent-soft)', color: 'var(--tg-accent)' }}
            >
              AI 2.0
            </span>
          </div>
          <p className="text-[11px] text-slate-400">Industrial Vision &amp; QA Suite</p>
        </div>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
        {visibleItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                clsx(
                  'group relative flex items-center justify-between rounded-xl px-3.5 py-2.5 text-sm font-medium transition-all',
                  isActive
                    ? 'border text-white shadow-sm'
                    : 'border border-transparent text-slate-400 hover:bg-slate-800/40 hover:text-slate-100'
                )
              }
              style={({ isActive }) =>
                isActive
                  ? {
                      background: 'var(--tg-accent-soft)',
                      borderColor: 'color-mix(in srgb, var(--tg-accent) 45%, transparent)',
                    }
                  : undefined
              }
            >
              <span className="flex items-center gap-3">
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </span>
              {item.badge && (
                <span
                  className="rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold"
                  style={{ background: 'var(--tg-accent-soft)', color: 'var(--tg-accent)' }}
                >
                  {item.badge}
                </span>
              )}
            </NavLink>
          );
        })}
      </nav>

      <div className="border-t border-slate-800/80 p-4">
        <div className="mb-3 rounded-xl border border-slate-800 bg-[#070D1D] px-3 py-2.5">
          <div className="flex items-center gap-2 text-xs font-medium text-emerald-400">
            <Activity className="h-3.5 w-3.5 animate-pulse" />
            <span>YOLO11 ONNX + SAHI Ready</span>
          </div>
          <p className="mt-1 truncate text-xs font-medium text-slate-200">{user?.full_name}</p>
          <p className="truncate font-mono text-[11px] text-slate-500">{user?.email}</p>
        </div>
        <button onClick={logout} className="tg-btn-secondary w-full justify-center py-2 text-xs">
          <LogOut className="h-3.5 w-3.5" />
          Sign Out
        </button>
      </div>
    </div>
  );

  return (
    <div className="tg-grid-bg flex min-h-screen">
      <CommandPalette open={cmdOpen} onClose={() => setCmdOpen(false)} />

      {/* Desktop Sidebar */}
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 border-r border-slate-800/80 bg-[#060C1A]/95 backdrop-blur-xl lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-72 border-r border-slate-800 bg-[#060C1A]">{sidebarContent}</div>
          <div className="flex-1 bg-black/60 backdrop-blur-sm" onClick={() => setMobileOpen(false)} />
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-800/70 bg-[#060C1A]/85 px-4 py-3 backdrop-blur-xl lg:px-8">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen((v) => !v)}
              className="rounded-lg border border-slate-800 p-2 text-slate-300 hover:bg-slate-800 lg:hidden"
              aria-label="Toggle Menu"
            >
              {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <div className="text-xs font-semibold uppercase tracking-widest text-slate-400">
              {visibleItems.find((i) => (i.end ? loc.pathname === i.to : loc.pathname.startsWith(i.to)))?.label || 'Workspace'}
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {/* Ctrl+K Command Trigger */}
            <button
              type="button"
              onClick={() => setCmdOpen(true)}
              className="hidden items-center gap-2 rounded-xl border border-slate-700/80 bg-[#070D1D] px-3 py-1.5 text-xs text-slate-400 transition hover:border-cyan-500/50 hover:text-white md:inline-flex"
            >
              <Command className="h-3.5 w-3.5" />
              <span>Quick Command</span>
              <kbd className="rounded border border-slate-700 px-1.5 py-0.5 font-mono text-[10px]">Ctrl K</kbd>
            </button>

            {/* High-Level Theme Switcher */}
            <div className="relative">
              <button
                type="button"
                onClick={() => setThemeMenu((v) => !v)}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-[#070D1D] px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/60"
              >
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: meta.swatch }} />
                <Palette className="h-3.5 w-3.5 text-slate-400" />
                <span className="hidden sm:inline">{meta.name}</span>
              </button>
              {themeMenu && (
                <div className="tg-panel absolute right-0 mt-2 w-56 p-1.5 shadow-2xl">
                  <p className="px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">Select Theme</p>
                  {THEMES.map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => {
                        setTheme(t.id);
                        setThemeMenu(false);
                      }}
                      className={clsx(
                        'flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs transition',
                        theme === t.id ? 'bg-cyan-500/15 text-white' : 'text-slate-300 hover:bg-slate-800/50'
                      )}
                    >
                      <span className="h-3 w-3 shrink-0 rounded-full ring-2 ring-white/20" style={{ backgroundColor: t.swatch }} />
                      <div className="min-w-0">
                        <p className="font-semibold">{t.name}</p>
                        <p className="text-[10px] text-slate-400">{t.tagline}</p>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <span className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium capitalize text-slate-300">
              {user?.role}
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1460px] flex-1 px-4 py-6 lg:px-8 lg:py-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
