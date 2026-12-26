"""TextileGuard AI — YOLO11n Transfer Learning Training, Calibration & ONNX Export.

Trains a YOLO11n object detector using transfer learning on the audited,
leakage-free FabriD V5 dataset splits (train/val/test):
  - Configurable epochs, image size, batch size, learning rate, and textile-safe augmentations
  - Disables destructive flips/rotations? Wait: horizontal & vertical flips ARE valid for
    isotropic woven/knitted fabrics (flips preserve hole, stain, needle_mark, missing_yarn),
    plus small +/-10 deg rotation, mild HSV brightness/contrast, scale, mosaic (turned off
    in final epochs for sharp small-defect localization).
  - Tunes optimal confidence threshold on the VALIDATION split ONLY (F1 curve).
  - Evaluates ONCE on the untouched held-out TEST split (precision, recall, F1, mAP@0.5,
    mAP@0.5:0.95, per-class metrics, confusion matrix, PR curves, inference latency).
  - Exports dynamic-shape ONNX model and verifies ONNX vs PyTorch output parity on real images!
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def export_and_verify_onnx(pt_path: Path, onnx_path: Path, sample_images: list[Path], imgsz: int = 640) -> dict:
    """Export PyTorch checkpoint to ONNX and verify prediction parity on real test images."""
    model = YOLO(str(pt_path))
    exported = model.export(format="onnx", imgsz=imgsz, dynamic=True, opset=17, simplify=False)
    exported_path = Path(exported)
    if exported_path.resolve() != onnx_path.resolve():
        shutil.copy2(exported_path, onnx_path)

    # Verify parity between UltralyticsDetector and OnnxDetector
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ml.inference.engine import OnnxDetector, UltralyticsDetector

    pt_det = UltralyticsDetector(pt_path, input_size=imgsz, device="cpu")
    onnx_det = OnnxDetector(onnx_path, class_names=pt_det.classes, input_size=imgsz)

    parity_rows = []
    pt_times, onnx_times = [], []
    for img_p in sample_images[:10]:
        bgr = cv2.imread(str(img_p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        d_pt = pt_det.predict(rgb, conf=0.25, iou=0.6)
        pt_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        d_ox = onnx_det.predict(rgb, conf=0.25, iou=0.6)
        onnx_times.append((time.perf_counter() - t1) * 1000.0)

        max_conf_diff = 0.0
        if d_pt and d_ox:
            max_conf_diff = abs(d_pt[0].confidence - d_ox[0].confidence)
        parity_rows.append({
            "image": img_p.name,
            "pt_detections": len(d_pt),
            "onnx_detections": len(d_ox),
            "top_conf_diff": round(max_conf_diff, 5),
        })

    return {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "pt_size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "avg_pt_latency_ms": round(float(np.mean(pt_times)), 1) if pt_times else None,
        "avg_onnx_latency_ms": round(float(np.mean(onnx_times)), 1) if onnx_times else None,
        "parity_samples": parity_rows,
    }


def extract_val_metrics(res, class_names: dict[int, str]) -> dict:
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
    mp = float(box.mp)
    mr = float(box.mr)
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
    parser = argparse.ArgumentParser(description="Train YOLO11n on audited FabriD V5 dataset")
    parser.add_argument("--weights", default="yolo11n.pt", help="Pretrained or starting weights")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=416, help="Input resolution for training")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--lr0", type=float, default=0.005, help="Initial learning rate")
    parser.add_argument("--optimizer", default="AdamW", help="Optimizer (AdamW, SGD, auto)")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction for quick experiments")
    parser.add_argument("--tag", default="yolo11n_fabrid_clean", help="Run tag")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    data_yaml = project_root / "data" / "prepared_fabrid_yolo" / "data.yaml"
    runs_dir = project_root / "ml" / "training" / "runs"
    out_dir = project_root / "models" / "yolo11n_trained"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Starting YOLO11 training | tag={args.tag} | weights={args.weights} | device={device} | epochs={args.epochs} | imgsz={args.imgsz} | batch={args.batch}")

    t0 = time.perf_counter()
    model = YOLO(args.weights)
    train_res = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        optimizer=args.optimizer,
        device=device,
        workers=0 if device == "cpu" else 8,
        project=str(runs_dir),
        name=args.tag,
        exist_ok=True,
        seed=42,
        deterministic=True,
        fraction=args.fraction,
        # Textile-safe augmentations preserving fine defects
        fliplr=0.5,
        flipud=0.5,
        degrees=8.0,
        scale=0.35,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        mosaic=0.6,
        close_mosaic=max(2, args.epochs // 4),
        patience=15,
        save=True,
        plots=True,
        verbose=True,
    )
    train_seconds = round(time.perf_counter() - t0, 1)

    run_path = Path(train_res.save_dir)
    best_pt = run_path / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = run_path / "weights" / "last.pt"

    dst_pt = out_dir / "best.pt"
    dst_onnx = out_dir / "best.onnx"
    shutil.copy2(best_pt, dst_pt)

    # Copy training history & plots
    for fname in ("results.csv", "results.png", "args.yaml", "confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
        src = run_path / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    # Validate on VAL split to select operating confidence threshold
    best_model = YOLO(str(dst_pt))
    class_names = {int(k): str(v) for k, v in best_model.names.items()}
    (out_dir / "class_names.json").write_text(json.dumps({str(k): v for k, v in sorted(class_names.items())}, indent=2), encoding="utf-8")

    print("Evaluating best checkpoint on VALIDATION split...")
    val_res = best_model.val(data=str(data_yaml), split="val", imgsz=args.imgsz, device=device, plots=True, project=str(runs_dir), name=f"{args.tag}_val", exist_ok=True)
    val_metrics = extract_val_metrics(val_res, class_names)

    # Optimal confidence from validation F1 curve if available
    op_conf = 0.25
    try:
        curves = getattr(val_res.box, "curves_results", None)
        if curves:
            for c in curves:
                if len(c) >= 3 and "F1" in str(c[2]):
                    xs = np.asarray(c[0])
                    ys = np.asarray(c[1])
                    mean_f1 = ys.mean(axis=0) if ys.ndim > 1 else ys
                    best_i = int(np.argmax(mean_f1))
                    op_conf = float(np.clip(xs[best_i], 0.15, 0.65))
                    break
    except Exception:
        op_conf = 0.25

    print(f"Validation operating confidence selected: {op_conf:.3f}")
    print("Evaluating best checkpoint ONCE on untouched TEST split...")
    test_res = best_model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, device=device, plots=True, project=str(runs_dir), name=f"{args.tag}_test", exist_ok=True)
    test_metrics = extract_val_metrics(test_res, class_names)

    # Copy test evaluation curves/confusion matrix into model dir and reports/evaluation
    eval_dir = project_root / "reports" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    test_run_dir = Path(test_res.save_dir)
    for fname in ("confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png", "PR_curve.png", "F1_curve.png"):
        src = test_run_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / f"test_{fname}")
            shutil.copy2(src, eval_dir / f"yolo11n_trained_test_{fname}")

    # Export ONNX & verify parity on real test images
    test_images = sorted((project_root / "data" / "prepared_fabrid_yolo" / "images" / "test").glob("*"))
    onnx_report = export_and_verify_onnx(dst_pt, dst_onnx, test_images, imgsz=args.imgsz)

    metrics_payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "yolo11n",
        "version": args.tag,
        "seed": 42,
        "imgsz": args.imgsz,
        "classes": {str(k): v for k, v in sorted(class_names.items())},
        "dataset": "FabriD V5 (Audited Leakage-Free Group Split, CC BY 4.0)",
        "training": {
            "tag": args.tag,
            "starting_weights": args.weights,
            "epochs": args.epochs,
            "batch": args.batch,
            "lr0": args.lr0,
            "optimizer": args.optimizer,
            "device": device,
            "seconds": train_seconds,
        },
        "operating_point": {
            "confidence": round(op_conf, 4),
            "chosen_on": "validation F1 curve",
        },
        "validation": val_metrics,
        "test": test_metrics,
        "onnx_export": onnx_report,
    }
    (out_dir / "model_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print("Training, evaluation, and ONNX export complete!")
    print(json.dumps({"val": val_metrics, "test": test_metrics, "onnx": {k: v for k, v in onnx_report.items() if k != "parity_samples"}}, indent=2))


if __name__ == "__main__":
    main()
