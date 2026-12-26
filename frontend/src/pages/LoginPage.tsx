import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { ArrowRight, Bot, Cpu, Lock, Mail, ScanSearch, ShieldCheck, User as UserIcon } from 'lucide-react';
import { useAuth } from '../lib/auth';

export function LoginPage() {
  const { login, register } = useAuth();
  const nav = useNavigate();
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (mode === 'login') {
        await login(email.trim(), password);
      } else {
        await register(email.trim(), password, fullName.trim());
      }
      nav('/', { replace: true });
    } catch (err: any) {
      setError(err?.message || 'Authentication failed.');
    } finally {
      setBusy(false);
    }
  };

  const fillDemo = (role: 'admin' | 'inspector') => {
    setMode('login');
    if (role === 'admin') {
      setEmail('admin@textileguard.ai');
      setPassword('AdminGuard2026!');
    } else {
      setEmail('inspector@textileguard.ai');
      setPassword('Inspector2026!');
    }
  };

  return (
    <div className="tg-grid-bg flex min-h-screen items-center justify-center px-4 py-10">
      <div className="grid w-full max-w-5xl overflow-hidden rounded-3xl border border-slate-800/90 bg-[#070E1F]/95 shadow-2xl lg:grid-cols-12">
        {/* Left Industrial Showcase */}
        <div className="relative hidden flex-col justify-between overflow-hidden border-r border-slate-800/80 bg-gradient-to-br from-[#0A1631] via-[#070E1F] to-[#050A15] p-10 lg:col-span-6 lg:flex">
          <div className="pointer-events-none absolute -left-20 -top-20 h-64 w-64 rounded-full bg-cyan-500/15 blur-3xl" />
          <div className="pointer-events-none absolute -bottom-16 -right-16 h-64 w-64 rounded-full bg-blue-600/15 blur-3xl" />

          <div>
            <div className="flex items-center gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 text-slate-950 shadow-glow">
                <ShieldCheck className="h-6 w-6 stroke-[2.4]" />
              </div>
              <div>
                <h1 className="text-xl font-bold tracking-tight text-white">TextileGuard AI</h1>
                <p className="text-xs text-cyan-300/90">Intelligent Fabric Quality Platform</p>
              </div>
            </div>

            <h2 className="mt-10 text-3xl font-bold leading-tight tracking-tight text-white">
              Precision computer vision &amp; agentic quality intelligence for modern textile inspection.
            </h2>
            <p className="mt-4 text-sm leading-relaxed text-slate-400">
              Detect needle marks, holes, missing yarns, and stains in milliseconds with real-time bounding boxes,
              transparent Pass/Review/Reject decision support, and the Textile Style Guide RAG assistant.
            </p>
          </div>

          <div className="mt-10 space-y-3">
            {[
              { icon: ScanSearch, title: 'YOLO11 ONNX Vision Engine', desc: 'Trained on leakage-free FabriD V5 with HOG+SVM baseline validation.' },
              { icon: Bot, title: 'Textile Style Guide AI Agent', desc: '8 live inspection & analytics tools backed by FAISS RAG citations.' },
              { icon: Cpu, title: 'Transparent QA Decision Engine', desc: 'Configurable Pass / Review / Reject severity rules & PDF reports.' },
            ].map((f) => (
              <div key={f.title} className="flex items-start gap-3 rounded-2xl border border-slate-800/80 bg-[#0B1429]/80 p-3.5">
                <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400">
                  <f.icon className="h-4 w-4" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-slate-100">{f.title}</p>
                  <p className="text-xs text-slate-400">{f.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right Form */}
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          className="flex flex-col justify-center p-8 sm:p-10 lg:col-span-6"
        >
          <div className="mb-6 flex rounded-xl border border-slate-800 bg-[#050A17] p-1">
            <button
              type="button"
              onClick={() => { setMode('login'); setError(null); }}
              className={`flex-1 rounded-lg py-2 text-sm font-semibold transition ${
                mode === 'login' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400 hover:text-white'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => { setMode('register'); setError(null); }}
              className={`flex-1 rounded-lg py-2 text-sm font-semibold transition ${
                mode === 'register' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400 hover:text-white'
              }`}
            >
              Create Account
            </button>
          </div>

          <h3 className="text-2xl font-bold text-white">
            {mode === 'login' ? 'Welcome back' : 'Create inspector account'}
          </h3>
          <p className="mt-1 text-sm text-slate-400">
            {mode === 'login'
              ? 'Authenticate to access live fabric inspection, analytics, and reports.'
              : 'Register for TextileGuard AI quality inspection workspace.'}
          </p>

          {error && (
            <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
              {error}
            </div>
          )}

          <form onSubmit={submit} className="mt-6 space-y-4">
            {mode === 'register' && (
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">Full Name</label>
                <div className="relative">
                  <UserIcon className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-slate-500" />
                  <input
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Ayesha Khan"
                    className="tg-input !pl-10"
                  />
                </div>
              </div>
            )}

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Work Email</label>
              <div className="relative">
                <Mail className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-slate-500" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="admin@textileguard.ai"
                  className="tg-input !pl-10"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Password</label>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-slate-500" />
                <input
                  type="password"
                  required
                  minLength={8}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••••••"
                  className="tg-input !pl-10"
                />
              </div>
            </div>

            <button type="submit" disabled={busy} className="tg-btn-primary mt-2 w-full py-3">
              {busy ? 'Authenticating…' : mode === 'login' ? 'Sign In to Platform' : 'Create Account'}
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <div className="mt-6 rounded-2xl border border-slate-800/80 bg-[#050A17]/90 p-4">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">Quick Local Demo Accounts</p>
            <div className="mt-2.5 grid grid-cols-2 gap-2">
              <button type="button" onClick={() => fillDemo('admin')} className="tg-btn-secondary py-2 text-xs">
                Fill Admin Demo
              </button>
              <button type="button" onClick={() => fillDemo('inspector')} className="tg-btn-secondary py-2 text-xs">
                Fill Inspector Demo
              </button>
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
}
