import React, { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { Activity, Shield, UserPlus, Users } from 'lucide-react';
import { api } from '../api/client';
import { formatDateTime, SectionHeader } from '../components/ui';

export function UsersPage() {
  const qc = useQueryClient();
  const [search, setSearch] = useState('');
  const [tab, setTab] = useState<'users' | 'activity'>('users');
  const [newEmail, setNewEmail] = useState('');
  const [newName, setNewName] = useState('');
  const [newPw, setNewPw] = useState('');
  const [newRole, setNewRole] = useState<'user' | 'admin'>('user');
  const [err, setErr] = useState<string | null>(null);

  const { data: usersPage } = useQuery({ queryKey: ['admin-users', search], queryFn: () => api.adminUsers(search) });
  const { data: activity } = useQuery({ queryKey: ['admin-activity'], queryFn: api.adminActivity, enabled: tab === 'activity' });

  const createUser = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    try {
      await api.adminCreateUser({ email: newEmail, full_name: newName, password: newPw, role: newRole });
      setNewEmail('');
      setNewName('');
      setNewPw('');
      qc.invalidateQueries({ queryKey: ['admin-users'] });
    } catch (e: any) {
      setErr(e?.message || 'Could not create user.');
    }
  };

  const toggleActive = async (id: string, current: boolean) => {
    try {
      await api.adminUpdateUser(id, { is_active: !current });
      qc.invalidateQueries({ queryKey: ['admin-users'] });
    } catch (e: any) {
      setErr(e?.message || 'Update failed.');
    }
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="User Management & Platform Audit"
        subtitle="Provision quality inspector accounts, manage administrator roles, and inspect security audit logs."
        action={
          <div className="flex rounded-xl border border-slate-800 bg-[#070D1D] p-1">
            <button onClick={() => setTab('users')} className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${tab === 'users' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'}`}>
              <Users className="mr-1 inline h-3.5 w-3.5" /> Accounts
            </button>
            <button onClick={() => setTab('activity')} className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${tab === 'activity' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'}`}>
              <Activity className="mr-1 inline h-3.5 w-3.5" /> Audit Log
            </button>
          </div>
        }
      />

      {err && <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{err}</div>}

      {tab === 'users' ? (
        <div className="grid gap-6 lg:grid-cols-12">
          <form onSubmit={createUser} className="tg-panel space-y-3 p-5 lg:col-span-4">
            <h2 className="flex items-center gap-2 text-sm font-bold text-white">
              <UserPlus className="h-4 w-4 text-cyan-400" /> Provision New User
            </h2>
            <input required value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="Full Name" className="tg-input text-xs" />
            <input type="email" required value={newEmail} onChange={(e) => setNewEmail(e.target.value)} placeholder="Email Address" className="tg-input text-xs" />
            <input type="password" required minLength={8} value={newPw} onChange={(e) => setNewPw(e.target.value)} placeholder="Temporary Password" className="tg-input text-xs" />
            <select value={newRole} onChange={(e) => setNewRole(e.target.value as any)} className="tg-input text-xs">
              <option value="user">Quality Inspector (user)</option>
              <option value="admin">Administrator (admin)</option>
            </select>
            <button type="submit" className="tg-btn-primary w-full py-2.5 text-xs">Create Account</button>
          </form>

          <div className="tg-panel overflow-hidden lg:col-span-8">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
              <h2 className="text-sm font-semibold text-white">Registered Accounts ({usersPage?.total ?? 0})</h2>
              <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search email or name..." className="tg-input w-56 py-1.5 text-xs" />
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#070D1D] text-slate-400">
                  <tr>
                    <th className="px-4 py-3">User</th>
                    <th className="px-4 py-3">Role</th>
                    <th className="px-4 py-3">Status</th>
                    <th className="px-4 py-3">Last Login</th>
                    <th className="px-4 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {(usersPage?.items || []).map((u) => (
                    <tr key={u.id} className="hover:bg-slate-800/30">
                      <td className="px-4 py-3">
                        <p className="font-semibold text-white">{u.full_name}</p>
                        <p className="font-mono text-[11px] text-slate-400">{u.email}</p>
                      </td>
                      <td className="px-4 py-3">
                        <span className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 capitalize text-cyan-300">
                          <Shield className="h-3 w-3" /> {u.role}
                        </span>
                      </td>
                      <td className="px-4 py-3">
                        <span className={u.is_active ? 'text-emerald-400' : 'text-rose-400'}>{u.is_active ? 'Active' : 'Disabled'}</span>
                      </td>
                      <td className="px-4 py-3 text-slate-400">{u.last_login_at ? formatDateTime(u.last_login_at) : 'Never'}</td>
                      <td className="px-4 py-3 text-right">
                        <button onClick={() => toggleActive(u.id, u.is_active)} className="tg-btn-secondary py-1 text-xs">
                          {u.is_active ? 'Disable' : 'Enable'}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : (
        <div className="tg-panel overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#070D1D] text-slate-400">
                <tr>
                  <th className="px-4 py-3">Timestamp</th>
                  <th className="px-4 py-3">Action</th>
                  <th className="px-4 py-3">User</th>
                  <th className="px-4 py-3">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {(activity?.items || []).map((a) => (
                  <tr key={a.id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 text-slate-400">{formatDateTime(a.created_at)}</td>
                    <td className="px-4 py-3 font-mono text-cyan-300">{a.action}</td>
                    <td className="px-4 py-3 text-slate-200">{a.user_email || 'system'}</td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-400">{JSON.stringify(a.details || {})}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </motion.div>
  );
}
