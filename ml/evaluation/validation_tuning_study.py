"""TextileGuard AI — Validation-Only Threshold & Inference Resolution Sensitivity Study.

Strictly tunes confidence threshold and inference image size on the VALIDATION split
(316 images) — NEVER touching the held-out test split — to justify the operating point.
Outputs:
  - reports/evaluation/validation_experiments.json
  - reports/evaluation/threshold_tuning_curve.png
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference.engine import TextileInferenceEngine


def _iou(a, b) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def eval_val_config(model_dir: Path, val_samples: list[tuple[np.ndarray, list]], confs: list[float], imgsz: int) -> list[dict]:
    engine = TextileInferenceEngine(model_dir, backend="onnx", input_size=imgsz)
    # Run once at lowest threshold (min(confs)) and filter predictions per threshold for exact & fast sweep!
    min_c = min(confs)
    cached_preds = []
    latencies = []
    for rgb, gt_boxes in val_samples:
        res = engine.inspect_rgb(rgb, conf=min_c, iou=0.60)
        cached_preds.append((res["raw_detections"], gt_boxes))
        latencies.append(res["inference_ms"])
    avg_ms = round(float(np.mean(latencies)), 2)

    rows = []
    for c in confs:
        tp = fp = fn = 0
        for preds, gt_boxes in cached_preds:
            kept = [p for p in preds if p.confidence >= c]
            matched = set()
            for p in kept:
                best_iou, best_gi = 0.0, -1
                for gi, gb in enumerate(gt_boxes):
                    if gi in matched or gb[0] != p.class_id:
                        continue
                    v = _iou((p.x1, p.y1, p.x2, p.y2), gb[1:])
                    if v > best_iou:
                        best_iou, best_gi = v, gi
                if best_iou >= 0.5 and best_gi >= 0:
                    matched.add(best_gi)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({
            "imgsz": imgsz,
            "confidence": c,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "avg_inference_ms": avg_ms,
        })
    return rows


def main():
    dataset_dir = PROJECT_ROOT / "data" / "prepared_fabrid_yolo"
    model_dir = PROJECT_ROOT / "models" / "active"
    eval_dir = PROJECT_ROOT / "reports" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_dir / "split_manifest.csv", encoding="utf-8") as f:
        val_rows = [r for r in csv.DictReader(f) if r["split"] == "val"]

    val_samples = []
    for row in val_rows:
        img_p = dataset_dir / "images" / "val" / row["filename"]
        lbl_p = dataset_dir / "labels" / "val" / f"{Path(row['filename']).stem}.txt"
        rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        gts = []
        if lbl_p.is_file():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])
                    gts.append((cls_id, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        val_samples.append((rgb, gts))

    confs = [0.10, 0.15, 0.21, 0.25, 0.30, 0.40, 0.50, 0.60]
    res_480 = eval_val_config(model_dir, val_samples, confs, imgsz=480)
    res_640 = eval_val_config(model_dir, val_samples, confs, imgsz=640)

    best_row = max(res_480 + res_640, key=lambda r: r["f1"])
    out = {
        "split_used": "validation_only (316 images; held-out test set untouched)",
        "best_operating_point": best_row,
        "experiments_imgsz_480": res_480,
        "experiments_imgsz_640": res_640,
    }
    (eval_dir / "validation_experiments.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Plot Precision, Recall, F1 vs Confidence Threshold for 640px vs 480px
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="#070D1D")
    xs = [r["confidence"] for r in res_640]

    axes[0].set_facecolor("#0E1525")
    axes[0].plot(xs, [r["precision"] * 100 for r in res_640], marker="o", color="#22D3EE", linewidth=2, label="Precision (640px)")
    axes[0].plot(xs, [r["recall"] * 100 for r in res_640], marker="s", color="#818CF8", linewidth=2, label="Recall (640px)")
    axes[0].plot(xs, [r["f1"] * 100 for r in res_640], marker="^", color="#10B981", linewidth=2.5, label="F1 Score (640px)")
    axes[0].axvline(best_row["confidence"], color="#F59E0B", linestyle="--", alpha=0.8, label=f"Best Val F1 ({best_row['confidence']:.2f})")
    axes[0].set_xlabel("Confidence Threshold")
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Validation Split — Confidence Threshold Sweep (640px)", color="#E2E8F0", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.2)

    axes[1].set_facecolor("#0E1525")
    axes[1].plot(xs, [r["f1"] * 100 for r in res_640], marker="o", color="#06B6D4", linewidth=2.5, label=f"640px ({res_640[0]['avg_inference_ms']} ms)")
    axes[1].plot(xs, [r["f1"] * 100 for r in res_480], marker="s", color="#F43F5E", linewidth=2.0, linestyle="--", label=f"480px ({res_480[0]['avg_inference_ms']} ms)")
    axes[1].set_xlabel("Confidence Threshold")
    axes[1].set_ylabel("Detection F1 @ IoU 0.5 (%)")
    axes[1].set_title("Validation Split — Resolution vs. Latency Trade-Off", color="#E2E8F0", fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    fig.savefig(eval_dir / "threshold_tuning_curve.png", dpi=150, facecolor="#070D1D")
    plt.close(fig)
    print("Validation tuning experiments complete! Best operating point:", json.dumps(best_row))


if __name__ == "__main__":
    main()
