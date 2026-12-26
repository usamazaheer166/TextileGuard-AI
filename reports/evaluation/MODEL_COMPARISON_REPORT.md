# TextileGuard AI — Model Comparison & Error Analysis Report

**Active Deployed Model**: `YOLO11s (800px, 94 epochs on Google Colab Tesla T4 GPU — 100% Leakage-Free Split)`

## 1. 4-Model Image-Level Comparison (Identical Untouched 316-Image FabriD V5 Test Split)

| Model | BBox Localization | Leak-Free Split | Binary Defective F1 | Binary Precision | 5-Class Macro F1 | 5-Class Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Classical Baseline (HOG + Color/Texture + RBF SVM) | No | Yes (0% leak) | 79.0% | 83.3% | 39.0% | 39.2% |
| YOLO11n — Local CPU Fresh Run (3 ep @ 320px) | Yes | Yes (0% leak) | 52.1% | 89.8% | 38.3% | 41.8% |
| **YOLO11s — Colab T4 GPU (94 ep @ 800px, Calibrated) [ACTIVE]** | **Yes** | **Yes (0% leak)** | **81.9%** | **97.1%** | **70.0%** | **69.6%** |
| YOLO11n — Prior Stage 2 Reference (50 ep @ 640px) | Yes | Prior split* | 86.1% | 96.9% | 78.8% | 77.5% |

> *Prior Stage 2 Reference was trained before our cluster-level re-split (so its clean-split score reflects partial split overlap; on its own untouched Stage 2 test set it scored Precision 53.6%, Recall 44.5%, mAP@0.5 42.4%, with `needle_mark` AP@0.5 = 24.1%).

## 2. Active YOLO11s (800px, 100% Leak-Free) Official Detection Metrics (316 Test Images, 644 Instances)

- **Overall Test mAP@0.5**: `39.9%` · **mAP@0.5:0.95**: `16.6%` · **Precision**: `45.9%` · **Recall**: `39.9%`
- **Breakthrough on Micro-Defect `needle_mark`**: AP@0.5 nearly **doubled** from `24.1%` (YOLO11n 640px) to **`46.8%`** (Precision `61.2%`, Recall `41.3%`)!
- **Validation-Calibrated Per-Class Thresholds**: `{"needle_mark": 0.14, "hole": 0.14, "missing_yarn": 0.18, "stain": 0.3}` → boosted Binary Defective F1 from `66.9%` to **`81.9%`** (Precision **`97.1%`**), Detection F1 from `37.0%` to **`46.7%`**, and cut small-box miss rate from `74.5%` down to **`55.0%`**.
- **ONNX Runtime CPU Latency (800px)**: `540.1 ms/image` (`36.02 MB` dynamic ONNX; PyTorch CPU `728.1 ms`).

| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| needle_mark | 61.2% | 41.3% | 49.4% | 46.8% | 13.5% |
| hole | 55.8% | 54.2% | 55.0% | 52.9% | 25.6% |
| missing_yarn | 17.5% | 19.3% | 18.4% | 12.5% | 3.3% |
| stain | 49.2% | 44.6% | 46.8% | 47.5% | 23.8% |

## 3. Independent External Cross-Domain Validation (DME Fabric — 97 Unseen Webcam Images)

- **Active YOLO11s (800px) Binary Precision**: **`92.3%`**, Recall `15.0%`, F1 `25.8%`
- **HOG+SVM Baseline Binary F1**: `70.8%`