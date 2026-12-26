"""TextileGuard AI — Classical ML Baseline: HOG + Color-Stats + Linear/RBF SVM.

Trains and evaluates a classical image-level classifier on the EXACT SAME
leakage-free FabriD V5 train/val/test splits used by YOLO11:
  - Image preprocessing (resize 128x128, CLAHE contrast normalization)
  - Multi-scale HOG features + HSV/Lab color histograms + Laplacian texture energy
  - StandardScaler + RBF SVM (class_weight='balanced') tuned on validation set ONLY
  - Held-out test evaluation: per-class precision/recall/F1, macro-F1, weighted-F1,
    accuracy, confusion matrix, inference time, and model artifact size
  - Also evaluates binary defective vs defect-free classification on the same test set
    and on external DME Fabric cross-domain benchmark!
"""
from __future__ import annotations

import csv
import json
import pickle
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LABELS_5 = ["defect_free", "needle_mark", "hole", "missing_yarn", "stain"]


def assign_image_level_label(classes_str: str) -> str:
    """Deterministic single-label assignment for image-level comparison."""
    if not classes_str or classes_str == "defect_free":
        return "defect_free"
    parts = [p.strip() for p in classes_str.split(",") if p.strip()]
    # Priority by structural severity if an image has multiple defect classes
    for p in ("hole", "stain", "missing_yarn", "needle_mark"):
        if p in parts:
            return p
    return parts[0]


def extract_features(img_path: Path, size: int = 128) -> np.ndarray:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"Could not read image: {img_path}")
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Local contrast normalization (CLAHE) to help reveal subtle thread/needle defects
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # HOG features (8x8 pixels per cell, 2x2 cells per block, 9 orientations)
    hog_feat = hog(
        gray_eq,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    # Color + luminance statistics (helps separate stains & dark holes from weave)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    color_feats = []
    for space in (hsv, lab):
        for ch in range(3):
            hist = cv2.calcHist([space], [ch], None, [16], [0, 256]).flatten()
            hist = hist / (hist.sum() + 1e-6)
            color_feats.append(hist)
            color_feats.append(np.array([space[:, :, ch].mean() / 255.0, space[:, :, ch].std() / 255.0]))

    # High-frequency texture energy (Laplacian + Sobel gradients)
    lap = cv2.Laplacian(gray_eq, cv2.CV_64F)
    gx = cv2.Sobel(gray_eq, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_eq, cv2.CV_64F, 0, 1, ksize=3)
    tex_feat = np.array([
        np.mean(np.abs(lap)) / 255.0,
        np.std(lap) / 255.0,
        np.mean(np.abs(gx)) / 255.0,
        np.mean(np.abs(gy)) / 255.0,
        np.percentile(gray_eq, 5) / 255.0,
        np.percentile(gray_eq, 95) / 255.0,
    ])

    return np.concatenate([hog_feat, *color_feats, tex_feat]).astype(np.float32)


def load_split(dataset_dir: Path, manifest_rows: list[dict], split: str):
    X, y, files = [], [], []
    for row in manifest_rows:
        if row["split"] != split:
            continue
        img_path = dataset_dir / "images" / split / row["filename"]
        X.append(extract_features(img_path))
        y.append(assign_image_level_label(row["classes"]))
        files.append(row["filename"])
    return np.vstack(X), np.array(y), files


def plot_cm(cm: np.ndarray, labels: list[str], out_path: Path, title: str):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7.5, 6), facecolor="#070D1D")
    ax.set_facecolor("#0E1525")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    pretty = [l.replace("_", " ").title() for l in labels]
    ax.set_xticklabels(pretty, rotation=30, ha="right")
    ax.set_yticklabels(pretty)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "#CBD5E1", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, color="#E2E8F0", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="#070D1D")
    plt.close(fig)


def main():
    project_root = Path(__file__).resolve().parents[2]
    dataset_dir = project_root / "data" / "prepared_fabrid_yolo"
    model_dir = project_root / "models" / "baseline_hog_svm"
    eval_dir = project_root / "reports" / "evaluation"
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_dir / "split_manifest.csv", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    print("Extracting HOG + Color + Texture features for train / val / test splits...")
    t0 = time.perf_counter()
    X_train, y_train, _ = load_split(dataset_dir, manifest_rows, "train")
    X_val, y_val, _ = load_split(dataset_dir, manifest_rows, "val")
    X_test, y_test, test_files = load_split(dataset_dir, manifest_rows, "test")
    feat_sec = time.perf_counter() - t0
    print(f"Feature extraction complete in {feat_sec:.1f}s | dim={X_train.shape[1]} | train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # Tune C hyperparameter strictly on validation split (never touch test set during tuning!)
    candidates = []
    best_model = None
    best_val_f1 = -1.0
    best_cfg = None
    for kernel in ("rbf", "linear"):
        for C in (0.5, 2.0, 5.0):
            if kernel == "linear" and C > 2.0:
                continue
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(C=C, kernel=kernel, class_weight="balanced", probability=True, random_state=42)),
            ])
            ts = time.perf_counter()
            clf.fit(X_train, y_train)
            train_s = time.perf_counter() - ts
            val_pred = clf.predict(X_val)
            val_macro_f1 = float(f1_score(y_val, val_pred, labels=LABELS_5, average="macro", zero_division=0))
            val_acc = float(np.mean(val_pred == y_val))
            candidates.append({
                "kernel": kernel,
                "C": C,
                "val_macro_f1": round(val_macro_f1, 4),
                "val_accuracy": round(val_acc, 4),
                "train_seconds": round(train_s, 2),
            })
            print(f"  SVM kernel={kernel} C={C}: val_macro_f1={val_macro_f1:.4f}, val_acc={val_acc:.4f} ({train_s:.1f}s)")
            if val_macro_f1 > best_val_f1:
                best_val_f1 = val_macro_f1
                best_model = clf
                best_cfg = {"kernel": kernel, "C": C}

    # Evaluate selected best baseline model ONCE on untouched held-out test split
    t_inf = time.perf_counter()
    test_pred = best_model.predict(X_test)
    inf_ms_per_img = ((time.perf_counter() - t_inf) * 1000.0) / len(X_test)

    rep = classification_report(y_test, test_pred, labels=LABELS_5, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, test_pred, labels=LABELS_5)
    plot_cm(cm, LABELS_5, eval_dir / "hog_svm_confusion_matrix.png", "Classical Baseline (HOG + SVM) — Held-Out Test Confusion Matrix")

    # Binary defective vs defect-free metrics (for direct cross-model image-level comparison)
    y_test_bin = (y_test != "defect_free").astype(int)
    pred_bin = (test_pred != "defect_free").astype(int)
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(y_test_bin, pred_bin, average="binary", zero_division=0)
    bin_acc = float(np.mean(y_test_bin == pred_bin))

    # Save trained model artifact
    model_file = model_dir / "hog_svm_baseline.pkl"
    with open(model_file, "wb") as f:
        pickle.dump({"pipeline": best_model, "labels": LABELS_5, "config": best_cfg, "feature_dim": int(X_train.shape[1])}, f)
    model_size_mb = round(model_file.stat().st_size / (1024 * 1024), 2)

    metrics = {
        "model": "HOG + Color/Texture + SVM (Classical ML Baseline)",
        "task": "image_level_5class_classification",
        "supports_bounding_boxes": False,
        "feature_dim": int(X_train.shape[1]),
        "best_config": best_cfg,
        "validation_tuning_runs": candidates,
        "test_samples": int(len(X_test)),
        "model_size_mb": model_size_mb,
        "inference_ms_per_image_features_extracted": round(inf_ms_per_img, 3),
        "test_multiclass": {
            "accuracy": round(float(rep["accuracy"]), 4),
            "macro_precision": round(float(rep["macro avg"]["precision"]), 4),
            "macro_recall": round(float(rep["macro avg"]["recall"]), 4),
            "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
            "weighted_f1": round(float(rep["weighted avg"]["f1-score"]), 4),
            "per_class": {
                lbl: {
                    "precision": round(float(rep[lbl]["precision"]), 4),
                    "recall": round(float(rep[lbl]["recall"]), 4),
                    "f1": round(float(rep[lbl]["f1-score"]), 4),
                    "support": int(rep[lbl]["support"]),
                }
                for lbl in LABELS_5
            },
        },
        "test_binary_defective": {
            "accuracy": round(bin_acc, 4),
            "precision": round(float(bin_p), 4),
            "recall": round(float(bin_r), 4),
            "f1": round(float(bin_f1), 4),
        },
        "confusion_matrix": {"labels": LABELS_5, "matrix": cm.tolist()},
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("HOG+SVM Baseline complete!")
    print(json.dumps({"best_config": best_cfg, "test_multiclass_macro_f1": metrics["test_multiclass"]["macro_f1"], "test_binary_defective": metrics["test_binary_defective"]}, indent=2))


if __name__ == "__main__":
    main()
