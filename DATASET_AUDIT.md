# TextileGuard AI — Dataset Audit & Leakage Prevention Report

Generated programmatically by `ml/preprocessing/audit_and_prepare.py` without modifying any original archive.

---

## 1. Primary Dataset — FabriD V5 (Roboflow v10)

- **Source**: [Roboflow Universe — Febric Defect Detection and Segm v10](https://universe.roboflow.com/sabbir-ahmed-rony-s-workspace/febric-defect-detection-and-segm/dataset/10)
- **License**: **CC BY 4.0**
- **Raw Archive Contents**:
  - `original_data/` (unannotated class folders): `Defect Free` (802), `Hole Defect` (582), `Missing Yarn Defect` (663), `Needle Mark Defect` (575), `Stain Defect` (544) = 3,166 raw photos.
  - `yolov11_annotated/`: 3,166 images (`train`: 2,216, `valid`: 475, `test`: 475) + 3,166 `.txt` label files.
- **Data Quality Checks**:
  - Corrupted images: **0**
  - Missing labels: **0**
  - Annotation composition: **5,218 polygon segmentation instances** + **2 bounding-box instances** (0 invalid lines, 0 out-of-bounds clamped coords, 0 degenerate boxes).
  - Image dimensions: `640×480` (1,405), `640×640` (583), `480×640` (524), `360×640` (379), `640×360` (269), plus 6 minor aspect variations.

### Data Leakage & Deduplication Findings (CRITICAL)
- **Exact MD5 Duplicates**: 0
- **Perceptual Near-Duplicate Pairs (`dHash` Hamming ≤ 3)**: 2,838 pairs
- **Exact Perceptual (`dHash` = 0, identical class set) Redundant Duplicates Removed**: **35 images**
- **Raw Roboflow Cross-Split Leakage Detected**: **36 source/perceptual clusters spanned across train/val/test** in the supplied Roboflow export!
- **Remediation**: All 3,131 clean images were grouped into **2,770 isolated source/perceptual clusters** (clustering canonical filename stems before `.rf.<hash>`, physical fabric specimen prefixes `F001_clean_*`, timestamp stems, and perceptual `dHash ≤ 3`) and re-split into stratified **80/10/10** splits with **0 cross-split cluster overlap** (verified programmatically in `tests/test_platform.py`).

### Clean Leakage-Free Split Distribution

| Split | Images | Share | Unique Clusters | Defective | Defect-Free (Negatives) | `needle_mark` Boxes | `hole` Boxes | `missing_yarn` Boxes | `stain` Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 2,499 | 79.81% | 2,191 | 1,864 | 635 | 2,071 | 546 | 689 | 713 |
| **Validation** | 316 | 10.09% | 299 | 239 | 77 | 259 | 88 | 82 | 93 |
| **Test (Untouched)** | 316 | 10.09% | 280 | 240 | 76 | 381 | 83 | 88 | 92 |
| **Total** | **3,131** | **100%** | **2,770** | **2,343** | **788** | **2,711** | **717** | **859** | **898** |

### Bounding-Box Relative Area Distribution (Key Insight for Error Analysis)

| Class | Total Instances | P10 Area (% img) | Median Area (% img) | P90 Area (% img) | Engineering Implication |
|---|---:|---:|---:|---:|---|
| `needle_mark` | 2,711 | 0.007% | **0.015%** | 0.071% | Extremely tiny clustered micro-defects; hardest class for single-scale detectors |
| `hole` | 717 | 0.070% | **0.311%** | 1.789% | Small-to-medium high-contrast structural ruptures |
| `stain` | 898 | 0.175% | **1.124%** | 7.889% | Medium-to-large surface discolorations |
| `missing_yarn` | 859 | 0.519% | **4.126%** | 22.807% | Long, narrow linear streaks with extreme aspect ratio |

### Visualizations Generated
- `reports/dataset_audit/dataset_distribution.png` — Split-wise class balance & log-scale bounding-box area boxplots
- `reports/dataset_audit/sample_annotations_grid.png` — Verified ground-truth bounding-box overlays across all 4 classes
- `data/prepared_fabrid_yolo/split_manifest.csv` — Complete image-level split & cluster provenance manifest

---

## 2. Secondary Dataset — DME Fabric (`20250129_Fabric_defects.zip`)

- **Total Images**: 97 (all `1920×1080` RGB JPEG, 0 corrupted, 0 exact duplicates, 0 near-duplicates at Hamming ≤ 4)
- **Annotation Type**: **Image-level classification folders ONLY** — **no bounding boxes, no segmentation masks**
- **Class Distribution**:
  - `broken thread`: 20
  - `damage`: 20
  - `holes`: 20
  - `Stain`: 20
  - `non defective`: 17

### Integration Decision (Strictly Justified)
**DO NOT MERGE** DME Fabric into FabriD V5 object-detection training because:
1. It lacks bounding-box / polygon annotations (fabricating boxes is invalid).
2. Its taxonomy does not map 1:1 to FabriD V5 (`broken thread` and `damage` have no direct FabriD equivalent).
3. It has only 97 webcam-domain (`1920×1080`) samples.

**Approved Role**: DME Fabric is used strictly as an **independent external cross-domain validation benchmark** (binary defective vs. non-defective evaluation + mapped 3-class subset `holes → hole`, `Stain → stain`, `non defective → defect_free`).

---

## 3. Data Augmentation & Synthetic Data Decision
- **Augmentations Applied (Training Split Only)**: Horizontal flip (`0.5`), vertical flip (`0.5` — valid for isotropic fabric weaves/knits), small rotation (`±8°`), scale jitter (`0.35`), mild HSV brightness/saturation/hue jitter, and mosaic (`0.6`, disabled in final epochs for crisp small-object localization).
- **Synthetic Data Decision**: FabriD V5 already provides **3,131 clean real-world annotated images** (5,185 defect bounding boxes + 788 clean negatives) across all 4 target classes, so synthetic image fabrication is **unnecessary** and avoided to preserve real-world data fidelity.
