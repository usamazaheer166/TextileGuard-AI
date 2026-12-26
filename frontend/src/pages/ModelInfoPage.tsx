import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { AlertTriangle, CheckCircle2, Cpu, Database, ShieldAlert } from 'lucide-react';
import { api } from '../api/client';
import { DefectBadge, SectionHeader } from '../components/ui';

export function ModelInfoPage() {
  const { data: model, isLoading } = useQuery({ queryKey: ['model-info'], queryFn: api.modelInfo });

  if (isLoading) return <div className="tg-panel p-8 text-sm text-slate-400">Loading model telemetry…</div>;
  if (!model) return null;

  const auditF5 = model.dataset_audit?.fabrid_v5;
  const auditDme = model.dataset_audit?.dme_fabric;

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="Model Information & Dataset Lineage"
        subtitle="Full transparency into model weights, ONNX runtime checksum, leakage-free FabriD V5 split, and verified held-out metrics."
      />

      {/* Active Runtime Card */}
      <div className="tg-panel grid gap-6 p-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <div className="flex items-center gap-2.5">
            <Cpu className="h-5 w-5 text-cyan-400" />
            <h2 className="text-lg font-bold text-white">Active Production Detector: {model.name || 'YOLO11n'}</h2>
            {model.loaded && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-semibold text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" /> Loaded
              </span>
            )}
          </div>
          <div className="mt-4 grid gap-3 sm:grid-cols-2 text-xs">
            {[
              ['Backend Engine', model.backend || 'onnxruntime'],
              ['Artifact File', `${model.file_name || 'best.onnx'} (${model.file_size_mb ?? '—'} MB)`],
              ['Input Resolution', `${model.input_size || 640} × ${model.input_size || 640} px`],
              ['Calibrated Threshold', `${model.default_confidence?.toFixed(3) ?? '0.25'} (${model.default_confidence_validated ? 'Val F1' : 'Default'})`],
              ['Model Version', model.version || 'local'],
              ['SHA-256 Digest', model.sha256 ? `${model.sha256.slice(0, 20)}…` : '—'],
            ].map(([k, v]) => (
              <div key={k} className="rounded-xl border border-slate-800 bg-[#070D1D] p-3">
                <p className="text-[11px] uppercase text-slate-400">{k}</p>
                <p className="mt-1 truncate font-mono font-semibold text-slate-100">{v}</p>
              </div>
            ))}
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-400">Supported Classes:</span>
            {(model.classes || []).map((c) => (
              <DefectBadge key={c} name={c} />
            ))}
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-[#070D1D] p-5 lg:col-span-5">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">Held-Out Test Metrics</p>
            <div className="mt-4 grid grid-cols-2 gap-3">
              {[
                ['mAP@0.5', model.test_metrics?.map50],
                ['mAP@0.5:0.95', model.test_metrics?.map50_95],
                ['Precision', model.test_metrics?.precision],
                ['Recall', model.test_metrics?.recall],
              ].map(([lbl, val]) => (
                <div key={String(lbl)} className="rounded-xl border border-slate-800 bg-[#0B1325] p-3 text-center">
                  <p className="text-[11px] text-slate-400">{lbl}</p>
                  <p className="mt-1 font-mono text-xl font-bold text-white">
                    {typeof val === 'number' ? `${(val * 100).toFixed(1)}%` : '—'}
                  </p>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
            <p className="flex items-center gap-1.5 font-semibold">
              <ShieldAlert className="h-4 w-4 shrink-0" /> Transparency Disclaimer
            </p>
            <p className="mt-1 text-[11px] leading-relaxed text-amber-100/90">{model.disclaimer}</p>
          </div>
        </div>
      </div>

      {/* Dataset Audit Summary */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="tg-panel p-6">
          <div className="flex items-center gap-2">
            <Database className="h-5 w-5 text-cyan-400" />
            <h3 className="text-base font-bold text-white">Primary Dataset: FabriD V5 (CC BY 4.0)</h3>
          </div>
          {auditF5 ? (
            <div className="mt-4 space-y-2 text-xs text-slate-300">
              <p>Raw annotated images: <strong className="font-mono text-white">{auditF5.raw_annotated_total}</strong> · Clean deduplicated: <strong className="font-mono text-white">{auditF5.clean_images_total}</strong></p>
              <p>Source/perceptual clusters: <strong className="font-mono text-white">{auditF5.unique_source_clusters}</strong></p>
              <p>Raw Roboflow leaked clusters fixed: <strong className="font-mono text-amber-300">{auditF5.raw_roboflow_leaked_clusters_across_splits}</strong> → Cross-split leakage now: <strong className="font-mono text-emerald-400">0</strong></p>
              <div className="mt-3 grid grid-cols-3 gap-2">
                {(['train', 'val', 'test'] as const).map((sp) => (
                  <div key={sp} className="rounded-xl border border-slate-800 bg-[#070D1D] p-3 text-center">
                    <p className="text-[10px] uppercase text-slate-400">{sp}</p>
                    <p className="mt-1 font-mono text-base font-bold text-cyan-300">{auditF5.split_stats?.[sp]?.images ?? '—'}</p>
                    <p className="text-[10px] text-slate-500">{auditF5.split_stats?.[sp]?.pct ?? 0}%</p>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-500">Dataset audit JSON not yet loaded.</p>
          )}
        </div>

        <div className="tg-panel p-6">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-5 w-5 text-amber-400" />
            <h3 className="text-base font-bold text-white">External Dataset: DME Fabric (97 images)</h3>
          </div>
          {auditDme ? (
            <div className="mt-4 space-y-2.5 text-xs text-slate-300">
              <p>Annotation format: <span className="font-mono text-amber-300">Classification folders only (No bounding boxes)</span></p>
              <p>Integration Policy: <span className="text-slate-200">{auditDme.integration_decision}</span></p>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {Object.entries(auditDme.class_distribution || {}).map(([k, v]) => (
                  <span key={k} className="rounded-lg border border-slate-700 bg-[#070D1D] px-2.5 py-1 font-mono text-[11px] text-slate-300">
                    {k}: {String(v)}
                  </span>
                ))}
              </div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-500">DME Fabric audit pending.</p>
          )}
        </div>
      </div>
    </motion.div>
  );
}
