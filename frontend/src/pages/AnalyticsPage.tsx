import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import { CLASS_STYLES, prettyClass, SectionHeader } from '../components/ui';

export function AnalyticsPage() {
  const { data: stats } = useQuery({ queryKey: ['summary'], queryFn: api.summary });
  const { data: model } = useQuery({ queryKey: ['model-info'], queryFn: api.modelInfo });

  const perClassChart = model?.per_class_test
    ? Object.entries(model.per_class_test).map(([cls, m]) => ({
        name: prettyClass(cls),
        precision: Number((m.precision * 100).toFixed(1)),
        recall: Number((m.recall * 100).toFixed(1)),
        f1: Number((m.f1 * 100).toFixed(1)),
        ap50: Number((m.ap50 * 100).toFixed(1)),
      }))
    : [];

  const comp = model?.comparison;
  const baselineChart = comp
    ? [
        {
          model: 'HOG+SVM Baseline',
          binaryF1: Number(((comp.classical_baseline_hog_svm?.image_level_binary_defective?.f1 || 0) * 100).toFixed(1)),
          macroF1: Number(((comp.classical_baseline_hog_svm?.image_level_5class?.macro_f1 || 0) * 100).toFixed(1)),
        },
        ...(comp.yolo11n_freshly_trained_cpu
          ? [
              {
                model: 'YOLO11n (Local CPU)',
                binaryF1: Number(((comp.yolo11n_freshly_trained_cpu?.held_out_eval?.image_level_binary_defective?.f1 || 0) * 100).toFixed(1)),
                macroF1: Number(((comp.yolo11n_freshly_trained_cpu?.held_out_eval?.image_level_5class?.macro_f1 || 0) * 100).toFixed(1)),
              },
            ]
          : []),
        ...(comp.yolo11s_colab_gpu_800_leakfree?.calibrated_test_eval
          ? [
              {
                model: 'YOLO11s 800px (GPU)',
                binaryF1: Number(((comp.yolo11s_colab_gpu_800_leakfree.calibrated_test_eval.image_binary?.f1 || 0) * 100).toFixed(1)),
                macroF1: Number(((comp.yolo11s_colab_gpu_800_leakfree.calibrated_test_eval.image_5class?.macro_f1 || 0) * 100).toFixed(1)),
              },
            ]
          : []),
        ...(comp.yolo11n_stage2_gpu_reference?.held_out_eval_on_clean_split
          ? [
              {
                model: 'YOLO11n (GPU 50ep)',
                binaryF1: Number(((comp.yolo11n_stage2_gpu_reference.held_out_eval_on_clean_split.image_level_binary_defective?.f1 || 0) * 100).toFixed(1)),
                macroF1: Number(((comp.yolo11n_stage2_gpu_reference.held_out_eval_on_clean_split.image_level_5class?.macro_f1 || 0) * 100).toFixed(1)),
              },
            ]
          : []),
      ]
    : [];

  const ea =
    comp?.yolo11n_stage2_gpu_reference?.held_out_eval_on_clean_split?.error_analysis ||
    comp?.yolo11n_freshly_trained_cpu?.held_out_eval?.error_analysis;
  const boost = model?.accuracy_boost;

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <SectionHeader
        title="Analytics & ML Performance"
        subtitle="Operational defect distributions combined with real held-out FabriD V5 benchmarks and error analysis."
      />

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Operational Defect Distribution */}
        <div className="tg-panel p-6">
          <h2 className="text-base font-semibold text-white">Live Defect Frequency &amp; Mean Confidence</h2>
          <p className="mb-4 text-xs text-slate-400">Aggregated from actual saved inspections in your database</p>
          {stats?.defect_distribution && stats.defect_distribution.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.defect_distribution.map((d) => ({ ...d, label: prettyClass(d.class_name), confPct: Number((d.average_confidence * 100).toFixed(1)) }))}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="label" stroke="#94A3B8" fontSize={11} />
                  <YAxis stroke="#94A3B8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B1325', border: '1px solid #1E293B', borderRadius: 12 }} />
                  <Legend />
                  <Bar dataKey="count" name="Detections" radius={[6, 6, 0, 0]}>
                    {stats.defect_distribution.map((d) => (
                      <Cell key={d.class_name} fill={CLASS_STYLES[d.class_name]?.color || '#06B6D4'} />
                    ))}
                  </Bar>
                  <Bar dataKey="confPct" name="Mean Score (%)" fill="#38BDF8" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-slate-800 text-xs text-slate-500">
              Run fabric inspections to populate operational analytics.
            </div>
          )}
        </div>

        {/* Per-Class Held-Out Detection Metrics */}
        <div className="tg-panel p-6">
          <h2 className="text-base font-semibold text-white">Held-Out Test Per-Class Metrics (%)</h2>
          <p className="mb-4 text-xs text-slate-400">Real test-split Precision, Recall, F1, and AP@0.5 for active model</p>
          {perClassChart.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perClassChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="name" stroke="#94A3B8" fontSize={11} />
                  <YAxis domain={[0, 100]} stroke="#94A3B8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B1325', border: '1px solid #1E293B', borderRadius: 12 }} />
                  <Legend />
                  <Bar dataKey="precision" name="Precision %" fill="#22D3EE" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="recall" name="Recall %" fill="#818CF8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="ap50" name="AP@0.5 %" fill="#10B981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center text-xs text-slate-500">Model metrics unavailable</div>
          )}
        </div>
      </div>

      {/* Classical Baseline vs Deep Learning Comparison + Error Analysis */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="tg-panel p-6 lg:col-span-7">
          <h2 className="text-base font-semibold text-white">Classical Baseline (HOG+SVM) vs. YOLO11</h2>
          <p className="mb-4 text-xs text-slate-400">Evaluated on identical leakage-free held-out FabriD V5 test split</p>
          {baselineChart.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={baselineChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="model" stroke="#94A3B8" fontSize={11} />
                  <YAxis domain={[0, 100]} stroke="#94A3B8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0B1325', border: '1px solid #1E293B', borderRadius: 12 }} />
                  <Legend />
                  <Bar dataKey="binaryF1" name="Binary Defective F1 (%)" fill="#06B6D4" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="macroF1" name="5-Class Macro F1 (%)" fill="#A78BFA" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center text-xs text-slate-500">Comparison report pending</div>
          )}
        </div>

        <div className="tg-panel p-6 lg:col-span-5">
          <h2 className="text-base font-semibold text-white">Error Analysis &amp; Hardest Failure Modes</h2>
          <p className="mb-4 text-xs text-slate-400">Audited false positives, false negatives &amp; external DME benchmark</p>
          {ea ? (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#070D1D] p-3">
                <span className="text-slate-400">False Alarms on Clean Fabric</span>
                <span className="font-mono font-bold text-amber-300">{ea.clean_images_with_false_alarms} images</span>
              </div>
              <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#070D1D] p-3">
                <span className="text-slate-400">Completely Missed Defective Images</span>
                <span className="font-mono font-bold text-rose-400">{ea.defective_images_completely_missed} images</span>
              </div>
              <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#070D1D] p-3">
                <span className="text-slate-400">Small Defects (&lt;1% image area) Miss Rate</span>
                <span className="font-mono font-bold text-rose-300">
                  {ea.small_box_miss_rate_pct}% ({ea.small_boxes_lt_1pct_missed}/{ea.small_boxes_lt_1pct_total})
                </span>
              </div>
              {comp?.external_dme_fabric_validation && (
                <div className="rounded-xl border border-cyan-500/25 bg-cyan-500/5 p-3">
                  <p className="font-semibold text-cyan-300">External DME Fabric Cross-Domain Benchmark (97 images)</p>
                  <p className="mt-1 text-slate-300">
                    YOLO11 Binary F1:{' '}
                    <span className="font-mono font-bold text-white">
                      {((comp.external_dme_fabric_validation.yolo_binary_defective?.f1 || 0) * 100).toFixed(1)}%
                    </span>{' '}
                    · HOG+SVM Binary F1:{' '}
                    <span className="font-mono font-bold text-white">
                      {((comp.external_dme_fabric_validation.hog_svm_binary_defective?.f1 || 0) * 100).toFixed(1)}%
                    </span>
                  </p>
                </div>
              )}
            </div>
          ) : (
            <div className="text-xs text-slate-500">Error analysis telemetry will appear once evaluation finishes.</div>
          )}
        </div>
      </div>

      {/* Accuracy Boost Benchmark: Standard vs Per-Class Calibration vs SAHI 2x2 Tiled */}
      {boost && (
        <div className="tg-panel p-6">
          <h2 className="text-base font-bold text-white">Accuracy Optimization Study — Standard vs. Per-Class Calibration vs. SAHI 2×2 Tiled Fusion</h2>
          <p className="mt-1 text-xs text-slate-400">Thresholds tuned strictly on the 316-image validation split and measured once on the untouched held-out test split.</p>
          <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#070D1D] text-slate-400">
                <tr>
                  <th className="px-4 py-3">Inference Strategy</th>
                  <th className="px-4 py-3">Det Precision</th>
                  <th className="px-4 py-3">Det Recall</th>
                  <th className="px-4 py-3">Det F1 (IoU≥0.5)</th>
                  <th className="px-4 py-3">5-Class Acc</th>
                  <th className="px-4 py-3">Binary F1</th>
                  <th className="px-4 py-3">Small-Box Miss</th>
                  <th className="px-4 py-3">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {[
                  ['Standard 640px (Uniform 0.21)', boost.standard_uniform_021],
                  ['Standard 640px (Per-Class Val Calibrated)', boost.standard_per_class_calibrated],
                  ['Ultra-Precision SAHI 2×2 Tiled + Calibrated', boost.sahi_2x2_tiled_per_class_calibrated],
                ]
                  .filter(([, b]) => Boolean(b))
                  .map(([label, b]: any) => (
                    <tr key={label} className="hover:bg-slate-800/30">
                      <td className="px-4 py-3 font-semibold text-white">{label}</td>
                      <td className="px-4 py-3 font-mono text-cyan-300">{(b.test.detection_iou50.precision * 100).toFixed(1)}%</td>
                      <td className="px-4 py-3 font-mono text-indigo-300">{(b.test.detection_iou50.recall * 100).toFixed(1)}%</td>
                      <td className="px-4 py-3 font-mono font-bold text-emerald-400">{(b.test.detection_iou50.f1 * 100).toFixed(1)}%</td>
                      <td className="px-4 py-3 font-mono text-slate-200">{(b.test.image_5class.accuracy * 100).toFixed(1)}%</td>
                      <td className="px-4 py-3 font-mono text-slate-200">{(b.test.image_binary.f1 * 100).toFixed(1)}%</td>
                      <td className="px-4 py-3 font-mono text-amber-300">{b.test.small_box_miss_rate_pct}%</td>
                      <td className="px-4 py-3 font-mono text-slate-400">{b.avg_ms} ms</td>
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
