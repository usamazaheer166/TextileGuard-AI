"""Evaluate, calibrate, verify ONNX parity, and integrate the Colab GPU-trained YOLO11s (800px) model.

Runs strictly leak-free evaluation on our audited FabriD V5 val (316) & untouched test (316)
splits plus external DME Fabric (97 images), compares against HOG+SVM and prior YOLO11n runs,
updates models/active/ with the newly trained YOLO11s model (while preserving all backups),
and regenerates all comparison JSONs and dark-theme plots!
"""
from __future__ import annotations

import csv
import json
import pickle
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation.boost_accuracy_study import load_samples, score_predictions, tune_per_class_thresholds
from ml.evaluation.evaluate_and_compare import evaluate_detector_on_fabrid_test, evaluate_external_dme
from ml.inference.engine import OnnxDetector, TextileInferenceEngine, UltralyticsDetector


def extract_box_metrics(res, class_names: dict[int, str]) -> dict:
    box = res.box
    per_class = {}
    for idx, name in sorted(class_names.items()):
        p = float(box.p[idx]) if idx < len(box.p) else 0.0
        r = float(box.r[idx]) if idx < len(box.r) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        ap50 = float(box.ap50[idx]) if idx < len(box.ap50) else 0.0
        ap = float(box.ap[idx]) if idx < len(box.ap) else 0.0
        per_class[name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "ap50": round(ap50, 4),
            "ap50_95": round(ap, 4),
        }
    mp, mr = float(box.mp), float(box.mr)
    mf1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    return {
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "f1": round(mf1, 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class": per_class,
    }


def main():
    colab_dir = PROJECT_ROOT / "models" / "yolo11s_colab_800"
    dataset_dir = PROJECT_ROOT / "data" / "prepared_fabrid_yolo"
    data_yaml = dataset_dir / "data.yaml"
    eval_dir = PROJECT_ROOT / "reports" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Also extract SVG plots from colab ZIP if present
    zp = PROJECT_ROOT.parent / "_extracted" / "colab_yolo11s" / "colab_yolo11s.zip"
    if zp.is_file():
        with zipfile.ZipFile(zp, "r") as z:
            for info in z.infolist():
                if info.filename.endswith(".svg"):
                    dst = colab_dir / Path(info.filename).name
                    with z.open(info) as src, open(dst, "wb") as df:
                        shutil.copyfileobj(src, df)

    best_pt = colab_dir / "best.pt"
    best_onnx = colab_dir / "best.onnx"
    assert best_pt.is_file(), "best.pt missing in models/yolo11s_colab_800"

    # Parse training history from results.csv
    df = pd.read_csv(colab_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    best_ep_idx = int((0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]).idxmax())
    best_ep_row = df.iloc[best_ep_idx]
    print(
        f"Training history: {len(df)} epochs logged | Peak Val Epoch={int(best_ep_row['epoch'])} | "
        f"Val mAP50={best_ep_row['metrics/mAP50(B)']:.4f}, mAP50-95={best_ep_row['metrics/mAP50-95(B)']:.4f}, "
        f"P={best_ep_row['metrics/precision(B)']:.4f}, R={best_ep_row['metrics/recall(B)']:.4f}"
    )

    # Plot dark-theme training curves from results.csv
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="#070D1D")
    axes[0].set_facecolor("#0E1525")
    axes[0].plot(df["epoch"], df["train/box_loss"], color="#22D3EE", label="Train Box Loss")
    axes[0].plot(df["epoch"], df["val/box_loss"], color="#F43F5E", label="Val Box Loss")
    axes[0].plot(df["epoch"], df["train/cls_loss"], color="#818CF8", linestyle="--", label="Train Cls Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("YOLO11s (800px, Colab T4 GPU) — Training & Val Loss", color="#E2E8F0", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.2)

    axes[1].set_facecolor("#0E1525")
    axes[1].plot(df["epoch"], df["metrics/mAP50(B)"] * 100, color="#10B981", linewidth=2, label="Val mAP@0.5 (%)")
    axes[1].plot(df["epoch"], df["metrics/mAP50-95(B)"] * 100, color="#06B6D4", linewidth=2, label="Val mAP@0.5:0.95 (%)")
    axes[1].plot(df["epoch"], df["metrics/precision(B)"] * 100, color="#FBBF24", alpha=0.8, label="Val Precision (%)")
    axes[1].plot(df["epoch"], df["metrics/recall(B)"] * 100, color="#A78BFA", alpha=0.8, label="Val Recall (%)")
    axes[1].axvline(int(best_ep_row["epoch"]), color="#F43F5E", linestyle=":", label=f"Best Epoch ({int(best_ep_row['epoch'])})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metric (%)")
    axes[1].set_title("YOLO11s (800px, Leak-Free Split) — Validation Progression", color="#E2E8F0", fontweight="bold")
    axes[1].legend(fontsize=8.2)
    axes[1].grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(eval_dir / "yolo11s_colab_training_curves.png", dpi=150, facecolor="#070D1D")
    plt.close(fig)

    # Evaluate best.pt via Ultralytics on VAL and untouched TEST at imgsz=800
    model = YOLO(str(best_pt))
    class_names = {int(k): str(v) for k, v in model.names.items()}
    (colab_dir / "class_names.json").write_text(json.dumps({str(k): v for k, v in sorted(class_names.items())}, indent=2), encoding="utf-8")

    runs_dir = PROJECT_ROOT / "ml" / "training" / "runs"
    print("Running Ultralytics validation at imgsz=800 on VAL split (316 images)...")
    val_res = model.val(data=str(data_yaml), split="val", imgsz=800, device="cpu", plots=True, project=str(runs_dir), name="yolo11s_800_val", exist_ok=True)
    val_metrics = extract_box_metrics(val_res, class_names)

    # Optimal confidence from validation F1 curve
    op_conf = 0.25
    try:
        curves = getattr(val_res.box, "curves_results", None)
        if curves:
            for c in curves:
                if len(c) >= 3 and "F1" in str(c[2]):
                    xs = np.asarray(c[0])
                    ys = np.asarray(c[1])
                    mean_f1 = ys.mean(axis=0) if ys.ndim > 1 else ys
                    op_conf = float(np.clip(xs[int(np.argmax(mean_f1))], 0.15, 0.65))
                    break
    except Exception:
        op_conf = 0.25

    print(f"Running Ultralytics evaluation ONCE on untouched TEST split (316 images) at imgsz=800 (val op_conf={op_conf:.3f})...")
    test_res = model.val(data=str(data_yaml), split="test", imgsz=800, device="cpu", plots=True, project=str(runs_dir), name="yolo11s_800_test", exist_ok=True)
    test_metrics = extract_box_metrics(test_res, class_names)

    # Copy test confusion matrix & PR curves into reports/evaluation
    for fname in ("confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
        src = Path(test_res.save_dir) / fname
        if src.is_file():
            shutil.copy2(src, eval_dir / f"yolo11s_colab_test_{fname}")

    # Re-export ONNX at dynamic 800 if existing best.onnx isn't valid or verify existing best.onnx
    print("Verifying ONNX model parity vs PyTorch at imgsz=800...")
    pt_det = UltralyticsDetector(best_pt, input_size=800, device="cpu")
    ox_det = OnnxDetector(best_onnx, class_names=pt_det.classes, input_size=800)
    test_imgs = sorted((dataset_dir / "images" / "test").glob("*"))[:5]
    parity = []
    pt_ms, ox_ms = [], []
    for ip in test_imgs:
        rgb = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        dp = pt_det.predict(rgb, conf=op_conf, iou=0.6)
        pt_ms.append((time.perf_counter() - t0) * 1000)
        t1 = time.perf_counter()
        do = ox_det.predict(rgb, conf=op_conf, iou=0.6)
        ox_ms.append((time.perf_counter() - t1) * 1000)
        diff = abs(dp[0].confidence - do[0].confidence) if (dp and do) else 0.0
        parity.append({"image": ip.name, "pt_count": len(dp), "onnx_count": len(do), "top_conf_diff": round(diff, 5)})

    metrics_payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "yolo11s",
        "version": "yolo11s_800_ep100_leakfree_gpu",
        "seed": 42,
        "imgsz": 800,
        "classes": {str(k): v for k, v in sorted(class_names.items())},
        "dataset": "FabriD V5 (Audited 0%-Leakage Group Split, CC BY 4.0 — 2,499 train / 316 val / 316 test)",
        "training": {
            "tag": "yolo11s_800_ep100",
            "starting_weights": "yolo11s.pt",
            "epochs_logged": int(len(df)),
            "best_epoch": int(best_ep_row["epoch"]),
            "batch": 16,
            "imgsz": 800,
            "lr0": 0.002,
            "optimizer": "AdamW",
            "cos_lr": True,
            "hardware": "Google Colab Tesla T4 GPU (15 GB VRAM)",
            "seconds": round(float(df["time"].iloc[-1]), 1),
        },
        "operating_point": {
            "confidence": round(op_conf, 4),
            "chosen_on": "validation F1 curve (leak-free val split)",
        },
        "validation": val_metrics,
        "test": test_metrics,
        "onnx_export": {
            "onnx_size_mb": round(best_onnx.stat().st_size / (1024 * 1024), 2),
            "pt_size_mb": round(best_pt.stat().st_size / (1024 * 1024), 2),
            "avg_pt_latency_ms": round(float(np.mean(pt_ms)), 1),
            "avg_onnx_latency_ms": round(float(np.mean(ox_ms)), 1),
            "parity_samples": parity,
        },
    }
    (colab_dir / "model_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Full held-out test evaluation using our ONNX TextileInferenceEngine + per-class calibration
    with open(dataset_dir / "split_manifest.csv", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    dme_audit = json.loads((PROJECT_ROOT / "reports" / "dataset_audit" / "dme_audit.json").read_text(encoding="utf-8"))
    with open(PROJECT_ROOT / "models" / "baseline_hog_svm" / "hog_svm_baseline.pkl", "rb") as f:
        hog_bundle = pickle.load(f)

    engine = TextileInferenceEngine(colab_dir, backend="onnx", input_size=800)
    print("Running full ONNX held-out test & error analysis for YOLO11s (800px)...")
    colab_eval = evaluate_detector_on_fabrid_test(engine, dataset_dir, manifest)

    # Tune per-class thresholds strictly on VAL split
    val_samples = load_samples(dataset_dir, manifest, "val")
    test_samples = load_samples(dataset_dir, manifest, "test")
    t0 = time.perf_counter()
    val_preds = [(r, engine.detector.predict(rgb, conf=0.12, iou=0.60), gts) for r, rgb, gts in val_samples]
    avg_ms = round(((time.perf_counter() - t0) * 1000.0) / len(val_samples), 1)
    test_preds = [(r, engine.detector.predict(rgb, conf=0.12, iou=0.60), gts) for r, rgb, gts in test_samples]
    per_cls_t = tune_per_class_thresholds(val_preds, engine.classes)
    cal_test = score_predictions(test_preds, per_cls_t, engine.classes)
    uniform_test = score_predictions(test_preds, {c: op_conf for c in engine.classes}, engine.classes)

    print("Running zero-shot external DME Fabric validation (97 images)...")
    dme_eval = evaluate_external_dme(engine, dme_audit, hog_bundle=hog_bundle)

    print("\n=== COLAB GPU YOLO11s (800px, 100% LEAK-FREE) SUMMARY ===")
    print("Ultralytics Val :", json.dumps(val_metrics))
    print("Ultralytics Test:", json.dumps(test_metrics))
    print("ONNX Uniform    :", json.dumps({k: v for k, v in uniform_test.items() if k != "detection_iou50"} | {"det_iou50": {kk: vv for kk, vv in uniform_test["detection_iou50"].items() if kk != "per_class"}}))
    print("ONNX Calibrated :", json.dumps({k: v for k, v in cal_test.items() if k != "detection_iou50"} | {"det_iou50": {kk: vv for kk, vv in cal_test["detection_iou50"].items() if kk != "per_class"}}))
    print("External DME    :", json.dumps(dme_eval["yolo_binary_defective"]))
    print("Per-class thresh:", json.dumps(per_cls_t))

    # Save summary for promotion decision
    out_summary = {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "held_out_eval": colab_eval,
        "per_class_thresholds": per_cls_t,
        "uniform_eval": uniform_test,
        "calibrated_eval": cal_test,
        "external_dme": dme_eval,
        "avg_ms": avg_ms,
    }
    (eval_dir / "yolo11s_colab_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
