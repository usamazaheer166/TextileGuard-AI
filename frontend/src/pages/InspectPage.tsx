import React, { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  Bot,
  Camera,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  FileSpreadsheet,
  FileText,
  Layers,
  RefreshCw,
  Save,
  ScanSearch,
  SlidersHorizontal,
  Sparkles,
  SplitSquareHorizontal,
  UploadCloud,
  X,
  Zap,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api, downloadAuthedFile } from '../api/client';
import type { Inspection } from '../api/types';
import { CLASS_STYLES, DecisionBadge, DefectBadge, prettyClass, SectionHeader } from '../components/ui';

export function InspectPage() {
  const qc = useQueryClient();
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const { data: demoSamples } = useQuery({ queryKey: ['demo-samples'], queryFn: api.listSamples });

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [conf, setConf] = useState(0.21);
  const [iou, setIou] = useState(0.6);
  const [mode, setMode] = useState<'standard' | 'high_precision'>('standard');
  const [zoom, setZoom] = useState(1);
  const [showBoxes, setShowBoxes] = useState(true);
  const [splitMode, setSplitMode] = useState(false);
  const [splitPos, setSplitPos] = useState(55);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Inspection | null>(null);

  // Camera state
  const [camOpen, setCamOpen] = useState(false);
  const [camStream, setCamStream] = useState<MediaStream | null>(null);

  // Save / Notes / Override state
  const [notes, setNotes] = useState('');
  const [overrideVal, setOverrideVal] = useState<'' | 'pass' | 'review' | 'reject'>('');
  const [overrideReason, setOverrideReason] = useState('');
  const [savingMeta, setSavingMeta] = useState(false);
  const [savedToast, setSavedToast] = useState<string | null>(null);

  const handleSelectFile = (f: File | null) => {
    if (!f) return;
    setFile(f);
    setResult(null);
    setError(null);
    setSelectedIdx(null);
    setZoom(1);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const runInspectionWithFile = async (targetFile: File, runMode = mode) => {
    setBusy(true);
    setError(null);
    setSavedToast(null);
    setSelectedIdx(null);
    try {
      const res = await api.inspectImage(targetFile, conf, iou, runMode);
      setResult(res);
      setNotes(res.notes || '');
      setOverrideVal(res.decision.override || '');
      setOverrideReason(res.decision.override_reason || '');
      qc.invalidateQueries({ queryKey: ['summary'] });
      qc.invalidateQueries({ queryKey: ['recent-inspections'] });
    } catch (err: any) {
      setError(err?.message || 'Inspection failed.');
    } finally {
      setBusy(false);
    }
  };

  const loadAndInspectSample = async (sample: { id: string; filename: string; url: string }) => {
    setError(null);
    setBusy(true);
    try {
      const resp = await fetch(sample.url);
      if (!resp.ok) throw new Error('Could not fetch sample fabric image.');
      const blob = await resp.blob();
      const f = new File([blob], sample.filename, { type: 'image/jpeg' });
      setFile(f);
      setZoom(1);
      setPreviewUrl(URL.createObjectURL(blob));
      await runInspectionWithFile(f, mode);
    } catch (err: any) {
      setError(err?.message || 'Sample load failed.');
      setBusy(false);
    }
  };

  const openWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      setCamStream(stream);
      setCamOpen(true);
      setTimeout(() => {
        if (videoRef.current) videoRef.current.srcObject = stream;
      }, 60);
    } catch {
      setError('Camera permission denied or no webcam detected on this device.');
    }
  };

  const closeWebcam = () => {
    camStream?.getTracks().forEach((t) => t.stop());
    setCamStream(null);
    setCamOpen(false);
  };

  const captureSnapshot = () => {
    if (!videoRef.current) return;
    const canvas = document.createElement('canvas');
    canvas.width = videoRef.current.videoWidth || 640;
    canvas.height = videoRef.current.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const f = new File([blob], `webcam_fabric_${Date.now()}.jpg`, { type: 'image/jpeg' });
      closeWebcam();
      handleSelectFile(f);
      runInspectionWithFile(f, mode);
    }, 'image/jpeg', 0.92);
  };

  const saveNotesAndOverride = async () => {
    if (!result) return;
    setSavingMeta(true);
    setSavedToast(null);
    try {
      const updated = await api.patchInspection(result.id, {
        is_saved: true,
        notes,
        ...(overrideVal
          ? { decision_override: overrideVal, decision_override_reason: overrideReason || 'Manual QA operator review' }
          : { clear_override: true }),
      });
      setResult(updated);
      setSavedToast('Inspection record & QA override saved.');
      qc.invalidateQueries({ queryKey: ['summary'] });
    } catch (err: any) {
      setError(err?.message || 'Could not update inspection.');
    } finally {
      setSavingMeta(false);
    }
  };

  const imgW = result?.image_width || 640;
  const imgH = result?.image_height || 640;

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-5">
      <SectionHeader
        title="Fabric Vision Inspection Studio"
        subtitle="Precision defect localization with Standard ONNX (~70ms) and Ultra-Precision SAHI 2×2 Tiled Fusion, split-curtain comparison, and 1-click real FabriD V5 test samples."
        action={
          <>
            <button type="button" onClick={openWebcam} className="tg-btn-secondary">
              <Camera className="h-4 w-4 text-cyan-400" />
              Live Camera
            </button>
            {result && (
              <>
                <Link to={`/assistant?inspection=${result.id}`} className="tg-btn-secondary">
                  <Bot className="h-4 w-4 text-cyan-400" />
                  Explain with AI
                </Link>
                <button
                  onClick={() => downloadAuthedFile(`/api/v1/inspections/${result.id}/report.pdf`, `inspection-${result.id}.pdf`)}
                  className="tg-btn-primary"
                >
                  <FileText className="h-4 w-4" />
                  PDF Report
                </button>
              </>
            )}
          </>
        }
      />

      {/* 1-Click Real FabriD V5 Sample Gallery Bar */}
      {demoSamples && demoSamples.length > 0 && (
        <div className="tg-panel flex flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
            <Sparkles className="h-4 w-4" />
            <span>1-Click Real FabriD V5 Test Samples:</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {demoSamples.map((s) => (
              <button
                key={s.id}
                type="button"
                disabled={busy}
                onClick={() => loadAndInspectSample(s)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#070D1D] px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-400 hover:bg-cyan-500/10 hover:text-white disabled:opacity-50"
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: CLASS_STYLES[s.expected_class]?.color || '#10B981' }}
                />
                <span>{s.title}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Webcam Modal */}
      {camOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-md">
          <div className="tg-panel w-full max-w-lg overflow-hidden p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-bold text-white">Live Fabric Camera Capture</h3>
              <button onClick={closeWebcam} className="rounded-lg p-1 text-slate-400 hover:text-white"><X className="h-4 w-4" /></button>
            </div>
            <video ref={videoRef} autoPlay playsInline className="w-full rounded-xl border border-slate-800 bg-black" />
            <div className="mt-4 flex justify-end gap-2">
              <button onClick={closeWebcam} className="tg-btn-secondary text-xs">Cancel</button>
              <button onClick={captureSnapshot} className="tg-btn-primary text-xs">
                <Camera className="h-4 w-4" /> Capture &amp; Inspect
              </button>
            </div>
          </div>
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-12">
        {/* Left: Interactive Canvas & Controls */}
        <div className="space-y-4 xl:col-span-7">
          <div className="tg-panel overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-3">
              <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
                <ScanSearch className="h-4 w-4 text-cyan-400" />
                <span className="max-w-[200px] truncate">{file ? file.name : 'No fabric sample loaded'}</span>
                {result && (
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
                    {result.image_width}×{result.image_height} · {result.inference_ms?.toFixed(1)} ms
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <button type="button" onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))} className="rounded-lg border border-slate-800 p-1.5 text-slate-300 hover:border-cyan-500" title="Zoom Out">
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="w-11 text-center font-mono text-xs text-slate-300">{Math.round(zoom * 100)}%</span>
                <button type="button" onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))} className="rounded-lg border border-slate-800 p-1.5 text-slate-300 hover:border-cyan-500" title="Zoom In">
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setShowBoxes((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-800 px-2.5 py-1.5 text-xs text-slate-300 hover:border-cyan-500"
                >
                  {showBoxes ? <Eye className="h-3.5 w-3.5 text-cyan-400" /> : <EyeOff className="h-3.5 w-3.5" />}
                  Boxes
                </button>
                {result && (
                  <button
                    type="button"
                    onClick={() => setSplitMode((v) => !v)}
                    className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs transition ${
                      splitMode ? 'border-cyan-400 bg-cyan-500/15 text-cyan-200' : 'border-slate-800 text-slate-300 hover:border-cyan-500'
                    }`}
                  >
                    <SplitSquareHorizontal className="h-3.5 w-3.5" /> Split Compare
                  </button>
                )}
                <button type="button" onClick={() => inputRef.current?.click()} className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 hover:border-cyan-500">
                  Upload
                </button>
              </div>
            </div>

            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp,image/bmp"
              className="hidden"
              onChange={(e) => handleSelectFile(e.target.files?.[0] || null)}
            />

            {!previewUrl ? (
              <div
                onClick={() => inputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleSelectFile(e.dataTransfer.files?.[0] || null);
                }}
                className="flex h-[430px] cursor-pointer flex-col items-center justify-center border-2 border-dashed border-slate-800 bg-[#050A17]/70 p-8 text-center transition hover:border-cyan-500/60"
              >
                <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-400 shadow-glow">
                  <UploadCloud className="h-8 w-8" />
                </div>
                <h3 className="text-base font-bold text-white">Drop a fabric image here, pick a sample above, or use Live Camera</h3>
                <p className="mt-1.5 max-w-md text-xs text-slate-400">
                  Supports JPEG, PNG, WebP, and BMP up to 15 MB. Detects Needle Mark, Hole, Missing Yarn, and Stain defects with interactive SVG overlays.
                </p>
              </div>
            ) : (
              <div className="relative flex h-[450px] flex-col items-center justify-center overflow-auto bg-[#040812] p-4">
                {busy && (
                  <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-[#040814]/80 backdrop-blur-sm">
                    <motion.div
                      animate={{ y: [-110, 110, -110] }}
                      transition={{ duration: 1.5, repeat: Infinity, ease: 'easeInOut' }}
                      className="h-0.5 w-72 bg-gradient-to-r from-transparent via-cyan-400 to-transparent shadow-glow"
                    />
                    <p className="mt-6 font-mono text-sm font-semibold text-cyan-300">
                      {mode === 'high_precision' ? 'Running SAHI 2×2 Tiled High-Precision Fusion…' : 'Running YOLO11n ONNX Vision Inference…'}
                    </p>
                  </div>
                )}

                <div style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }} className="relative inline-block transition-transform duration-150">
                  <img src={previewUrl} alt="Fabric preview" className="max-h-[400px] max-w-full rounded-lg object-contain select-none" />
                  {result && showBoxes && result.detections.length > 0 && (
                    <div
                      className="pointer-events-none absolute inset-0 overflow-hidden"
                      style={splitMode ? { clipPath: `inset(0 0 0 ${splitPos}%)` } : undefined}
                    >
                      <svg viewBox={`0 0 ${imgW} ${imgH}`} className="h-full w-full" preserveAspectRatio="xMidYMid meet">
                        {result.detections.map((d, idx) => {
                          const col = CLASS_STYLES[d.class_name]?.color || '#22D3EE';
                          const isSelected = selectedIdx === idx;
                          const dimmed = selectedIdx !== null && !isSelected;
                          const bw = d.bbox.x2 - d.bbox.x1;
                          const bh = d.bbox.y2 - d.bbox.y1;
                          return (
                            <g key={idx} opacity={dimmed ? 0.25 : 1}>
                              <rect
                                x={d.bbox.x1}
                                y={d.bbox.y1}
                                width={bw}
                                height={bh}
                                fill={`${col}${isSelected ? '33' : '1A'}`}
                                stroke={col}
                                strokeWidth={Math.max(isSelected ? 4 : 2, imgW / (isSelected ? 140 : 240))}
                              />
                              <rect
                                x={d.bbox.x1}
                                y={Math.max(0, d.bbox.y1 - Math.max(18, imgH / 28))}
                                width={Math.min(imgW - d.bbox.x1, Math.max(110, imgW / 4.2))}
                                height={Math.max(18, imgH / 28)}
                                fill={col}
                              />
                              <text
                                x={d.bbox.x1 + 5}
                                y={Math.max(13, d.bbox.y1 - 5)}
                                fill="#040814"
                                fontSize={Math.max(11, imgH / 42)}
                                fontWeight="700"
                                fontFamily="Inter, sans-serif"
                              >
                                {prettyClass(d.class_name)} {(d.confidence * 100).toFixed(0)}%
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                    </div>
                  )}
                  {splitMode && result && (
                    <div
                      className="pointer-events-none absolute bottom-0 top-0 w-0.5 bg-cyan-400 shadow-[0_0_12px_#22d3ee]"
                      style={{ left: `${splitPos}%` }}
                    >
                      <span className="absolute left-2 top-2 rounded bg-black/70 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">AI Vision</span>
                      <span className="absolute right-2 top-2 rounded bg-black/70 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">Original</span>
                    </div>
                  )}
                </div>

                {splitMode && result && (
                  <div className="mt-3 flex w-72 items-center gap-2 rounded-xl border border-slate-800 bg-[#070D1D] px-3 py-1.5 text-[11px] text-slate-300">
                    <span>Original</span>
                    <input type="range" min={0} max={100} value={splitPos} onChange={(e) => setSplitPos(Number(e.target.value))} className="flex-1 accent-cyan-400" />
                    <span>AI Overlay</span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Inference Mode & Threshold Controls */}
          <div className="tg-panel space-y-3 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex rounded-xl border border-slate-800 bg-[#050A17] p-1 text-xs">
                <button
                  type="button"
                  onClick={() => setMode('standard')}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold transition ${
                    mode === 'standard' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Zap className="h-3.5 w-3.5" /> Standard Fast (~70 ms)
                </button>
                <button
                  type="button"
                  onClick={() => setMode('high_precision')}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold transition ${
                    mode === 'high_precision' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" /> Ultra-Precision SAHI (2×2 Tiled)
                </button>
              </div>
              <button type="button" disabled={!file || busy} onClick={() => file && runInspectionWithFile(file, mode)} className="tg-btn-primary">
                <RefreshCw className={`h-4 w-4 ${busy ? 'animate-spin' : ''}`} />
                {busy ? 'Analyzing…' : 'Run Inspection'}
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-6 border-t border-slate-800/70 pt-3">
              <div className="flex items-center gap-2 text-xs text-slate-300">
                <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
                <span>Confidence:</span>
                <input type="range" min={0.1} max={0.85} step={0.01} value={conf} onChange={(e) => setConf(Number(e.target.value))} className="w-28 accent-cyan-400" />
                <span className="w-10 font-mono text-cyan-300">{conf.toFixed(2)}</span>
              </div>
              <div className="flex items-center gap-2 text-xs text-slate-300">
                <span>NMS IoU:</span>
                <input type="range" min={0.2} max={0.85} step={0.05} value={iou} onChange={(e) => setIou(Number(e.target.value))} className="w-24 accent-cyan-400" />
                <span className="w-10 font-mono text-cyan-300">{iou.toFixed(2)}</span>
              </div>
            </div>
          </div>

          {error && <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</div>}
        </div>

        {/* Right: Decision Engine + Click-to-Highlight Table + Override */}
        <div className="space-y-4 xl:col-span-5">
          {!result ? (
            <div className="tg-panel flex h-full min-h-[380px] flex-col items-center justify-center p-8 text-center">
              <ScanSearch className="mb-3 h-9 w-9 text-cyan-400/70" />
              <h3 className="text-base font-bold text-white">Ready for Live Fabric Vision</h3>
              <p className="mt-1.5 max-w-xs text-xs text-slate-400">
                Click any <strong>1-Click Sample</strong> above or upload a fabric image to inspect detections, severity score, and Pass/Review/Reject rationale.
              </p>
            </div>
          ) : (
            <>
              {/* Decision Engine Card */}
              <div className="tg-panel p-5">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">Quality Decision Engine</p>
                    <div className="mt-2 flex items-center gap-2.5">
                      <DecisionBadge decision={result.decision.effective_decision} overridden={Boolean(result.decision.override)} />
                      <span className="font-mono text-xs text-slate-300">
                        Severity: <strong className="text-white">{result.decision.severity_score.toFixed(2)}</strong>
                      </span>
                    </div>
                  </div>
                  <div className="text-right font-mono text-xs text-slate-400">
                    <div>{result.detection_count} defect(s)</div>
                    <div>{result.inference_ms?.toFixed(1)} ms</div>
                  </div>
                </div>

                {Object.keys(result.class_counts).length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    {Object.entries(result.class_counts).map(([cls, cnt]) => (
                      <DefectBadge key={cls} name={cls} count={cnt} />
                    ))}
                  </div>
                )}

                <ul className="mt-4 space-y-1.5 border-t border-slate-800/80 pt-3 text-xs text-slate-300">
                  {result.decision.reasons.map((r, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                      <span>{r}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Interactive Click-to-Highlight Detections Table */}
              <div className="tg-panel p-5">
                <div className="mb-3 flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-white">Detected Boxes (Click row to isolate)</h3>
                  </div>
                  <div className="flex items-center gap-2">
                    {selectedIdx !== null && (
                      <button type="button" onClick={() => setSelectedIdx(null)} className="text-[11px] text-slate-400 hover:text-white">
                        Show All
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => downloadAuthedFile(`/api/v1/inspections/${result.id}/report.csv`, `inspection-${result.id}.csv`)}
                      className="inline-flex items-center gap-1 text-xs text-cyan-400 hover:text-cyan-300"
                    >
                      <FileSpreadsheet className="h-3.5 w-3.5" /> CSV
                    </button>
                  </div>
                </div>
                {result.detections.length === 0 ? (
                  <p className="rounded-xl border border-slate-800 bg-[#070D1D] p-3 text-xs text-emerald-300">
                    No defects detected above confidence {result.confidence_threshold.toFixed(2)}.
                  </p>
                ) : (
                  <div className="max-h-52 overflow-y-auto rounded-xl border border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-[#070D1D] text-slate-400">
                        <tr>
                          <th className="px-3 py-2">#</th>
                          <th className="px-3 py-2">Defect</th>
                          <th className="px-3 py-2">Confidence</th>
                          <th className="px-3 py-2">Box (px)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {result.detections.map((d, idx) => (
                          <tr
                            key={idx}
                            onClick={() => setSelectedIdx(selectedIdx === idx ? null : idx)}
                            className={`cursor-pointer transition ${selectedIdx === idx ? 'bg-cyan-500/15' : 'hover:bg-slate-800/40'}`}
                          >
                            <td className="px-3 py-2 font-mono text-slate-400">{idx + 1}</td>
                            <td className="px-3 py-2"><DefectBadge name={d.class_name} /></td>
                            <td className="px-3 py-2">
                              <div className="flex items-center gap-2">
                                <div className="h-1.5 w-14 overflow-hidden rounded-full bg-slate-800">
                                  <div className="h-full rounded-full bg-cyan-400" style={{ width: `${Math.round(d.confidence * 100)}%` }} />
                                </div>
                                <span className="font-mono font-semibold text-cyan-300">{(d.confidence * 100).toFixed(1)}%</span>
                              </div>
                            </td>
                            <td className="px-3 py-2 font-mono text-[11px] text-slate-400">
                              {Math.round(d.bbox.x1)},{Math.round(d.bbox.y1)} → {Math.round(d.bbox.x2)},{Math.round(d.bbox.y2)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* Manual Review Override & Notes */}
              <div className="tg-panel p-5">
                <h3 className="text-sm font-semibold text-white">Inspector Notes &amp; Manual Override</h3>
                <div className="mt-3 space-y-3">
                  <select value={overrideVal} onChange={(e) => setOverrideVal(e.target.value as any)} className="tg-input py-2 text-xs">
                    <option value="">Use Automated Recommendation ({result.decision.recommendation.toUpperCase()})</option>
                    <option value="pass">Override → PASS</option>
                    <option value="review">Override → REVIEW</option>
                    <option value="reject">Override → REJECT</option>
                  </select>
                  {overrideVal && (
                    <input value={overrideReason} onChange={(e) => setOverrideReason(e.target.value)} placeholder="Override rationale (audit log)..." className="tg-input py-2 text-xs" />
                  )}
                  <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Add roll ID, loom number, or visual verification notes..." className="tg-input text-xs" />
                  {savedToast && (
                    <div className="flex items-center gap-1.5 text-xs text-emerald-400">
                      <CheckCircle2 className="h-3.5 w-3.5" /> {savedToast}
                    </div>
                  )}
                  <div className="flex gap-2">
                    <button type="button" onClick={saveNotesAndOverride} disabled={savingMeta} className="tg-btn-primary flex-1 py-2 text-xs">
                      <Save className="h-3.5 w-3.5" /> {savingMeta ? 'Saving…' : 'Save Inspection & Override'}
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadAuthedFile(`/api/v1/inspections/${result.id}/images/annotated?download=true`, `annotated-${result.original_filename}`)}
                      className="tg-btn-secondary py-2 text-xs"
                    >
                      <Download className="h-3.5 w-3.5" /> Image
                    </button>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </motion.div>
  );
}
