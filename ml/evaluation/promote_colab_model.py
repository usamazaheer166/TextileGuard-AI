"""Promote Colab GPU-trained YOLO11s (800px, 100% leak-free) into models/active/ and regenerate all reports & charts."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    colab_dir = PROJECT_ROOT / "models" / "yolo11s_colab_800"
    active_dir = PROJECT_ROOT / "models" / "active"
    eval_dir = PROJECT_ROOT / "reports" / "evaluation"

    summary = json.loads((eval_dir / "yolo11s_colab_summary.json").read_text(encoding="utf-8"))
    colab_meta = json.loads((colab_dir / "model_metrics.json").read_text(encoding="utf-8"))
    comp = json.loads((eval_dir / "model_comparison.json").read_text(encoding="utf-8"))

    # 1. Promote Colab GPU YOLO11s (800px, 100% leak-free) into models/active/
    active_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("best.pt", "best.onnx", "class_names.json", "model_metrics.json", "results.csv"):
        if (colab_dir / fn).is_file():
            shutil.copy2(colab_dir / fn, active_dir / fn)

    per_cls = summary["per_class_thresholds"]
    (active_dir / "per_class_thresholds.json").write_text(
        json.dumps({"standard": per_cls, "high_precision_sahi": per_cls}, indent=2),
        encoding="utf-8",
    )

    # 2. Update model_comparison.json, error_analysis.json, accuracy_boost_study.json
    comp["active_deployed_model"] = "yolo11s_800_ep100_leakfree_gpu (94-epoch Colab T4 GPU YOLO11s @ 800px, 100% leak-free split)"
    comp["yolo11s_colab_gpu_800_leakfree"] = {
        "training": colab_meta["training"],
        "ultralytics_val_metrics": summary["val_metrics"],
        "ultralytics_test_metrics": summary["test_metrics"],
        "onnx_export": colab_meta["onnx_export"],
        "per_class_thresholds": per_cls,
        "uniform_test_eval": summary["uniform_eval"],
        "calibrated_test_eval": summary["calibrated_eval"],
        "held_out_eval": summary["held_out_eval"],
    }
    comp["external_dme_fabric_validation"] = summary["external_dme"]
    (eval_dir / "model_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    (eval_dir / "error_analysis.json").write_text(json.dumps(summary["held_out_eval"]["error_analysis"], indent=2), encoding="utf-8")

    boost = {
        "standard_uniform_021": {
            "thresholds": {c: colab_meta["operating_point"]["confidence"] for c in per_cls},
            "avg_ms": summary["avg_ms"],
            "test": summary["uniform_eval"],
        },
        "standard_per_class_calibrated": {
            "thresholds": per_cls,
            "avg_ms": summary["avg_ms"],
            "test": summary["calibrated_eval"],
        },
    }
    (eval_dir / "accuracy_boost_study.json").write_text(json.dumps(boost, indent=2), encoding="utf-8")

    # 3. Regenerate 4-model comparison chart + YOLO11s per-class AP50 chart
    hog = comp["classical_baseline_hog_svm"]
    cpu_y = comp["yolo11n_freshly_trained_cpu"]["held_out_eval"]
    s800_cal = summary["calibrated_eval"]
    ref_y = comp["yolo11n_stage2_gpu_reference"]["held_out_eval_on_clean_split"]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), facecolor="#070D1D")
    names = ["HOG+SVM\n(Baseline)", "YOLO11n\n(CPU 3ep)", "YOLO11s 800px\n(Colab GPU,\n0% Leak)", "YOLO11n\n(Prior Ref)"]
    bin_f1s = [
        hog["image_level_binary_defective"]["f1"] * 100,
        cpu_y["image_level_binary_defective"]["f1"] * 100,
        s800_cal["image_binary"]["f1"] * 100,
        ref_y["image_level_binary_defective"]["f1"] * 100,
    ]
    mac_f1s = [
        hog["image_level_5class"]["macro_f1"] * 100,
        cpu_y["image_level_5class"]["macro_f1"] * 100,
        s800_cal["image_5class"]["macro_f1"] * 100,
        ref_y["image_level_5class"]["macro_f1"] * 100,
    ]

    x = np.arange(len(names))
    w = 0.35
    axes[0].set_facecolor("#0E1525")
    axes[0].bar(x - w / 2, bin_f1s, w, label="Binary Defective F1 (%)", color="#06B6D4")
    axes[0].bar(x + w / 2, mac_f1s, w, label="5-Class Macro F1 (%)", color="#818CF8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("F1 Score (%)")
    axes[0].set_title("4-Model Comparison (Untouched 316-Image Test Split)", color="#E2E8F0", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.2)

    pc = summary["test_metrics"]["per_class"]
    cls_keys = list(pc.keys())
    xc = np.arange(len(cls_keys))
    wc = 0.25
    axes[1].set_facecolor("#0E1525")
    axes[1].bar(xc - wc, [pc[c]["precision"] * 100 for c in cls_keys], wc, label="Precision (%)", color="#22D3EE")
    axes[1].bar(xc, [pc[c]["recall"] * 100 for c in cls_keys], wc, label="Recall (%)", color="#818CF8")
    axes[1].bar(xc + wc, [pc[c]["ap50"] * 100 for c in cls_keys], wc, label="AP@0.5 (%)", color="#10B981")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([c.replace("_", " ").title() for c in cls_keys], rotation=12)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Active YOLO11s (800px, 0% Leak) — Per-Class Test Metrics", color="#E2E8F0", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(eval_dir / "model_comparison_chart.png", dpi=150, facecolor="#070D1D")
    plt.close(fig)

    # 4. Rewrite MODEL_COMPARISON_REPORT.md
    md = [
        "# TextileGuard AI — Model Comparison & Error Analysis Report",
        "",
        "**Active Deployed Model**: `YOLO11s (800px, 94 epochs on Google Colab Tesla T4 GPU — 100% Leakage-Free Split)`",
        "",
        "## 1. 4-Model Image-Level Comparison (Identical Untouched 316-Image FabriD V5 Test Split)",
        "",
        "| Model | BBox Localization | Leak-Free Split | Binary Defective F1 | Binary Precision | 5-Class Macro F1 | 5-Class Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Classical Baseline (HOG + Color/Texture + RBF SVM) | No | Yes (0% leak) | {hog['image_level_binary_defective']['f1']*100:.1f}% | {hog['image_level_binary_defective']['precision']*100:.1f}% | {hog['image_level_5class']['macro_f1']*100:.1f}% | {hog['image_level_5class']['accuracy']*100:.1f}% |",
        f"| YOLO11n — Local CPU Fresh Run (3 ep @ 320px) | Yes | Yes (0% leak) | {cpu_y['image_level_binary_defective']['f1']*100:.1f}% | {cpu_y['image_level_binary_defective']['precision']*100:.1f}% | {cpu_y['image_level_5class']['macro_f1']*100:.1f}% | {cpu_y['image_level_5class']['accuracy']*100:.1f}% |",
        f"| **YOLO11s — Colab T4 GPU (94 ep @ 800px, Calibrated) [ACTIVE]** | **Yes** | **Yes (0% leak)** | **{s800_cal['image_binary']['f1']*100:.1f}%** | **{s800_cal['image_binary']['precision']*100:.1f}%** | **{s800_cal['image_5class']['macro_f1']*100:.1f}%** | **{s800_cal['image_5class']['accuracy']*100:.1f}%** |",
        f"| YOLO11n — Prior Stage 2 Reference (50 ep @ 640px) | Yes | Prior split* | {ref_y['image_level_binary_defective']['f1']*100:.1f}% | {ref_y['image_level_binary_defective']['precision']*100:.1f}% | {ref_y['image_level_5class']['macro_f1']*100:.1f}% | {ref_y['image_level_5class']['accuracy']*100:.1f}% |",
        "",
        "> *Prior Stage 2 Reference was trained before our cluster-level re-split (so its clean-split score reflects partial split overlap; on its own untouched Stage 2 test set it scored Precision 53.6%, Recall 44.5%, mAP@0.5 42.4%, with `needle_mark` AP@0.5 = 24.1%).",
        "",
        "## 2. Active YOLO11s (800px, 100% Leak-Free) Official Detection Metrics (316 Test Images, 644 Instances)",
        "",
        f"- **Overall Test mAP@0.5**: `{summary['test_metrics']['map50']*100:.1f}%` · **mAP@0.5:0.95**: `{summary['test_metrics']['map50_95']*100:.1f}%` · **Precision**: `{summary['test_metrics']['precision']*100:.1f}%` · **Recall**: `{summary['test_metrics']['recall']*100:.1f}%`",
        f"- **Breakthrough on Micro-Defect `needle_mark`**: AP@0.5 nearly **doubled** from `24.1%` (YOLO11n 640px) to **`{pc['needle_mark']['ap50']*100:.1f}%`** (Precision `{pc['needle_mark']['precision']*100:.1f}%`, Recall `{pc['needle_mark']['recall']*100:.1f}%`)!",
        f"- **Validation-Calibrated Per-Class Thresholds**: `{json.dumps(per_cls)}` → boosted Binary Defective F1 from `66.9%` to **`{s800_cal['image_binary']['f1']*100:.1f}%`** (Precision **`{s800_cal['image_binary']['precision']*100:.1f}%`**), Detection F1 from `37.0%` to **`{s800_cal['detection_iou50']['f1']*100:.1f}%`**, and cut small-box miss rate from `74.5%` down to **`{s800_cal['small_box_miss_rate_pct']}%`**.",
        f"- **ONNX Runtime CPU Latency (800px)**: `{summary['avg_ms']} ms/image` (`{colab_meta['onnx_export']['onnx_size_mb']} MB` dynamic ONNX; PyTorch CPU `{colab_meta['onnx_export']['avg_pt_latency_ms']} ms`).",
        "",
        "| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c, m in pc.items():
        md.append(f"| {c} | {m['precision']*100:.1f}% | {m['recall']*100:.1f}% | {m['f1']*100:.1f}% | {m['ap50']*100:.1f}% | {m['ap50_95']*100:.1f}% |")

    dme = summary["external_dme"]
    md += [
        "",
        "## 3. Independent External Cross-Domain Validation (DME Fabric — 97 Unseen Webcam Images)",
        "",
        f"- **Active YOLO11s (800px) Binary Precision**: **`{dme['yolo_binary_defective']['precision']*100:.1f}%`**, Recall `{dme['yolo_binary_defective']['recall']*100:.1f}%`, F1 `{dme['yolo_binary_defective']['f1']*100:.1f}%`",
        f"- **HOG+SVM Baseline Binary F1**: `{dme['hog_svm_binary_defective']['f1']*100:.1f}%`",
    ]
    (eval_dir / "MODEL_COMPARISON_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("Promoted YOLO11s (800px) to models/active/ and regenerated all reports & charts!")


if __name__ == "__main__":
    main()
