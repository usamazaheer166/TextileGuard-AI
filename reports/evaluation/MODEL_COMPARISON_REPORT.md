# TextileGuard AI — Model Comparison & Error Analysis Report

**Active Deployed Model**: `yolo11n_stage2_reference (50-epoch GPU-trained YOLO11n; outscored CPU-trained run)`

## 1. Image-Level Model Comparison (Identical Held-Out FabriD V5 Test Split)

| Model | Localization (BBox) | Binary Defective F1 | 5-Class Macro F1 | 5-Class Accuracy |
|---|---:|---:|---:|---:|
| Classical Baseline (HOG + Color/Texture + SVM) | No | 79.0% | 39.0% | 39.2% |
| YOLO11n (Freshly Trained Local CPU Run) | Yes | 52.1% | 38.3% | 41.8% |
| YOLO11n (50-Epoch GPU Reference) | Yes | 86.1% | 78.8% | 77.5% |

## 2. Detection-Specific Metrics (Active Model on Held-Out Test Split, IoU ≥ 0.5)

- **Operating Confidence**: `0.211`
- **Average ONNX CPU Latency**: `70.0 ms` (p95: `93.0 ms`)
- **Overall Detection Precision / Recall / F1**: `63.7%` / `58.5%` / `61.0%`

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| needle_mark | 237 | 137 | 144 | 63.4% | 62.2% | 62.8% |
| hole | 50 | 26 | 33 | 65.8% | 60.2% | 62.9% |
| missing_yarn | 34 | 33 | 54 | 50.7% | 38.6% | 43.9% |
| stain | 56 | 19 | 36 | 74.7% | 60.9% | 67.1% |

## 3. Error Analysis (False Positives, False Negatives & Difficult Classes)

- **False Alarms on Clean Fabric Images**: `6` clean test images triggered >=1 false detection.
- **Completely Missed Defective Images**: `54` defective test images returned zero detections.
- **Small-Object Miss Rate (<1% image area)**: `196/502` (`39.0%`) missed — confirms `needle_mark` and thin `missing_yarn` remain the hardest defect classes at single-scale resolution.

## 4. Independent External Cross-Domain Validation (DME Fabric — 97 Unseen Images)

- **Active YOLO11n Binary Defective F1**: `38.8%` (Precision `87.0%`, Recall `25.0%`)
- **HOG+SVM Baseline Binary Defective F1**: `70.8%`
- **Mapped 3-Class Exact Match (`holes`/`Stain`/`non defective`)**: `19/57` (`33.3%`)

> Domain shift between FabriD V5 and DME Fabric webcam images clearly impacts recall on unseen defect types (`broken thread`, `damage`), confirming why DME Fabric was not blindly merged into training and why human-in-the-loop review remains essential.