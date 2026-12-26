import React, { useEffect, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { CheckCircle2, KeyRound, Save, Sliders, User } from 'lucide-react';
import { api } from '../api/client';
import type { DecisionRules } from '../api/types';
import { useAuth } from '../lib/auth';
import { SectionHeader } from '../components/ui';

export function SettingsPage() {
  const { user, refreshUser } = useAuth();
  const { data: rulesData } = useQuery({ queryKey: ['decision-rules'], queryFn: api.getDecisionRules });

  const [rules, setRules] = useState<DecisionRules>({
    reject_high_conf: 0.45,
    reject_total_defects: 3,
    reject_needle_mark_count: 5,
    reject_severity_score: 3.0,
    uncertainty_margin: 0.12,
  });
  const [rulesSaved, setRulesSaved] = useState<string | null>(null);

  const [fullName, setFullName] = useState(user?.full_name || '');
  const [profileMsg, setProfileMsg] = useState<string | null>(null);

  const [curPw, setCurPw] = useState('');
  const [newPw, setNewPw] = useState('');
  const [pwMsg, setPwMsg] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    if (rulesData?.rules) setRules(rulesData.rules);
  }, [rulesData]);

  const saveRules = async (e: React.FormEvent) => {
    e.preventDefault();
    setRulesSaved(null);
    await api.updateDecisionRules(rules);
    setRulesSaved('Decision engine thresholds updated.');
  };

  const saveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setProfileMsg(null);
    await api.updateMe(fullName);
    await refreshUser();
    setProfileMsg('Profile updated.');
  };

  const submitPw = async (e: React.FormEvent) => {
    e.preventDefault();
    setPwMsg(null);
    try {
      await api.changePassword(curPw, newPw);
      setCurPw('');
      setNewPw('');
      setPwMsg({ ok: true, text: 'Password updated successfully.' });
    } catch (err: any) {
      setPwMsg({ ok: false, text: err?.message || 'Could not update password.' });
    }
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="Platform & Quality Decision Settings"
        subtitle="Configure project-defined Pass / Review / Reject severity rules and manage your inspector profile."
      />

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Quality Decision Engine Rules */}
        <form onSubmit={saveRules} className="tg-panel space-y-4 p-6 lg:col-span-7">
          <div className="flex items-center gap-2">
            <Sliders className="h-5 w-5 text-cyan-400" />
            <h2 className="text-base font-bold text-white">Quality Decision Engine Thresholds</h2>
          </div>
          <p className="text-xs text-slate-400">
            These rules govern automated Pass / Review / Reject recommendations on every new inspection.
          </p>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs text-slate-300">High-Severity (Hole) Reject Confidence</label>
              <input
                type="number"
                step="0.05"
                min="0.1"
                max="0.95"
                value={rules.reject_high_conf}
                onChange={(e) => setRules({ ...rules, reject_high_conf: Number(e.target.value) })}
                className="tg-input font-mono"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Auto-Reject Total Defects Count</label>
              <input
                type="number"
                min="1"
                max="20"
                value={rules.reject_total_defects}
                onChange={(e) => setRules({ ...rules, reject_total_defects: Number(e.target.value) })}
                className="tg-input font-mono"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Needle Mark Cluster Reject Count</label>
              <input
                type="number"
                min="1"
                max="50"
                value={rules.reject_needle_mark_count}
                onChange={(e) => setRules({ ...rules, reject_needle_mark_count: Number(e.target.value) })}
                className="tg-input font-mono"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Composite Severity Score Reject Limit</label>
              <input
                type="number"
                step="0.25"
                min="0.5"
                max="20"
                value={rules.reject_severity_score}
                onChange={(e) => setRules({ ...rules, reject_severity_score: Number(e.target.value) })}
                className="tg-input font-mono"
              />
            </div>
            <div className="sm:col-span-2">
              <label className="mb-1 block text-xs text-slate-300">Uncertainty Margin Above Confidence Threshold</label>
              <input
                type="number"
                step="0.02"
                min="0.02"
                max="0.4"
                value={rules.uncertainty_margin}
                onChange={(e) => setRules({ ...rules, uncertainty_margin: Number(e.target.value) })}
                className="tg-input font-mono"
              />
            </div>
          </div>

          {rulesSaved && (
            <p className="flex items-center gap-1.5 text-xs text-emerald-400">
              <CheckCircle2 className="h-4 w-4" /> {rulesSaved}
            </p>
          )}
          <button type="submit" className="tg-btn-primary">
            <Save className="h-4 w-4" /> Save Decision Rules
          </button>
        </form>

        {/* Profile & Security */}
        <div className="space-y-6 lg:col-span-5">
          <form onSubmit={saveProfile} className="tg-panel space-y-4 p-6">
            <div className="flex items-center gap-2">
              <User className="h-5 w-5 text-cyan-400" />
              <h2 className="text-base font-bold text-white">Inspector Profile</h2>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Email</label>
              <input disabled value={user?.email || ''} className="tg-input opacity-60" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Full Name</label>
              <input value={fullName} onChange={(e) => setFullName(e.target.value)} className="tg-input" required />
            </div>
            {profileMsg && <p className="text-xs text-emerald-400">{profileMsg}</p>}
            <button type="submit" className="tg-btn-secondary w-full">Update Profile</button>
          </form>

          <form onSubmit={submitPw} className="tg-panel space-y-4 p-6">
            <div className="flex items-center gap-2">
              <KeyRound className="h-5 w-5 text-cyan-400" />
              <h2 className="text-base font-bold text-white">Change Password</h2>
            </div>
            <input type="password" required value={curPw} onChange={(e) => setCurPw(e.target.value)} placeholder="Current password" className="tg-input" />
            <input type="password" required minLength={8} value={newPw} onChange={(e) => setNewPw(e.target.value)} placeholder="New password (8+ chars, letter & digit)" className="tg-input" />
            {pwMsg && <p className={`text-xs ${pwMsg.ok ? 'text-emerald-400' : 'text-rose-300'}`}>{pwMsg.text}</p>}
            <button type="submit" className="tg-btn-secondary w-full">Update Password</button>
          </form>
        </div>
      </div>
    </motion.div>
  );
}
