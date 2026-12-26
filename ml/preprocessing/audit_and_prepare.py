"""TextileGuard AI — Comprehensive Dataset Audit & Leakage-Free Split Pipeline.

Audits both supplied datasets (FabriD V5 and DME Fabric) without modifying raw archives:
  1. Image decoding & corruption validation
  2. Annotation parsing, polygon -> normalized bbox conversion, and invalid bbox detection
  3. Exact MD5 duplicate & perceptual dHash near-duplicate detection
  4. Source-stem / fabric-ID group clustering to prevent cross-split data leakage
  5. Class frequency, image dimensions, aspect ratios, and defect-area distribution analysis
  6. Generates stratified, group-isolated train/val/test YOLO detection dataset (80/10/10)
  7. Generates visualization charts (class distribution, bbox sizes, sample overlays)
  8. Outputs machine-readable JSON audit reports + split manifests
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

CLASS_NAMES = {
    0: "needle_mark",
    1: "hole",
    2: "missing_yarn",
    3: "stain",
}

RAW_CLASS_MAP = {
    "Needle Mark Defect": 0,
    "hole Defect": 1,
    "missing yarn Defect": 2,
    "stain Defect": 3,
}

CLASS_COLORS_BGR = {
    0: (242, 189, 34),   # cyan/amber
    1: (68, 68, 239),    # red
    2: (246, 130, 59),   # blue
    3: (129, 185, 16),   # emerald
}


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img_rgb: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def extract_source_group(filename: str) -> str:
    """Extract canonical source stem before Roboflow `.rf.<hash>` and angle/crop suffixes."""
    stem = filename
    for marker in ("_jpg.rf.", "_jpeg.rf.", "_png.rf.", "_JPG.rf.", ".rf."):
        if marker in stem:
            stem = stem.split(marker)[0]
            break
    else:
        stem = Path(stem).stem

    # Strip trailing `_result` or Roboflow duplicate counters like ` (1)`
    stem = re.sub(r"_result$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\s*\(\d+\)$", "", stem)

    # Group multi-shot captures of the same physical fabric specimen e.g. F001_clean_Far2 -> F001_clean
    m_fabric = re.match(r"^(F\d+_[a-zA-Z]+)", stem)
    if m_fabric:
        return m_fabric.group(1).lower()

    # Keep timestamp base e.g. IMG_20260505_224541
    m_img = re.match(r"^(IMG_\d{8}_\d{6})", stem)
    if m_img:
        return m_img.group(1).lower()

    return stem.lower()


def parse_yolo_label_to_bboxes(label_path: Path) -> tuple[list[tuple[int, float, float, float, float]], dict]:
    """Parse YOLO bbox or polygon annotation file -> list of valid (cls, cx, cy, w, h) boxes."""
    stats = {"polygon_lines": 0, "bbox_lines": 0, "invalid_lines": 0, "clamped_coords": 0, "degenerate_boxes": 0}
    boxes: list[tuple[int, float, float, float, float]] = []
    if not label_path.is_file():
        return boxes, stats
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return boxes, stats
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            stats["invalid_lines"] += 1
            continue
        try:
            cls_id = int(float(parts[0]))
            nums = [float(x) for x in parts[1:]]
        except ValueError:
            stats["invalid_lines"] += 1
            continue
        if cls_id not in CLASS_NAMES:
            stats["invalid_lines"] += 1
            continue
        if len(nums) == 4:
            stats["bbox_lines"] += 1
            cx, cy, w, h = nums
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        elif len(nums) >= 6 and len(nums) % 2 == 0:
            stats["polygon_lines"] += 1
            xs = nums[0::2]
            ys = nums[1::2]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
        else:
            stats["invalid_lines"] += 1
            continue

        raw_coords = (x1, y1, x2, y2)
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))
        if (x1, y1, x2, y2) != raw_coords:
            stats["clamped_coords"] += 1

        bw, bh = x2 - x1, y2 - y1
        if bw < 1e-4 or bh < 1e-4:
            stats["degenerate_boxes"] += 1
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        boxes.append((cls_id, cx, cy, bw, bh))
    return boxes, stats


def audit_dme_fabric(dme_root: Path) -> dict:
    """Independently audit DME Fabric dataset (classification folder structure)."""
    dataset_dir = dme_root / "20250129_Fabric_defects" / "Dataset"
    records = []
    class_counts = Counter()
    corrupted = []
    dims = Counter()
    md5_map: dict[str, list[str]] = defaultdict(list)
    dhashes: list[tuple[str, int]] = []

    for cls_dir in sorted(dataset_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        cls_name = cls_dir.name
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file():
                continue
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = im.size
                    arr = np.array(im)
                md5 = compute_md5(img_path)
                dh = compute_dhash(arr)
                rel = str(img_path.relative_to(dataset_dir))
                class_counts[cls_name] += 1
                dims[f"{w}x{h}"] += 1
                md5_map[md5].append(rel)
                dhashes.append((rel, dh))
                records.append({
                    "rel_path": rel,
                    "abs_path": str(img_path.resolve()),
                    "dme_class": cls_name,
                    "mapped_fabrid_class": {
                        "holes": "hole",
                        "Stain": "stain",
                        "non defective": "defect_free",
                        "broken thread": "unmapped_broken_thread",
                        "damage": "unmapped_damage",
                    }.get(cls_name, "unmapped"),
                    "width": w,
                    "height": h,
                    "md5": md5,
                    "dhash": f"{dh:016x}",
                })
            except Exception as e:
                corrupted.append({"file": str(img_path), "error": str(e)})

    exact_dups = {k: v for k, v in md5_map.items() if len(v) > 1}
    near_dup_pairs = []
    for i in range(len(dhashes)):
        for j in range(i + 1, len(dhashes)):
            dist = hamming_distance(dhashes[i][1], dhashes[j][1])
            if dist <= 4:
                near_dup_pairs.append({"a": dhashes[i][0], "b": dhashes[j][0], "hamming": dist})

    return {
        "dataset": "DME Fabric (20250129_Fabric_defects)",
        "annotation_type": "image_level_classification_folders_only",
        "has_bounding_boxes": False,
        "has_segmentation_masks": False,
        "total_images": len(records),
        "corrupted_images": len(corrupted),
        "corrupted_details": corrupted,
        "class_distribution": dict(class_counts),
        "dimensions_distribution": dict(dims.most_common(10)),
        "exact_duplicate_groups": len(exact_dups),
        "near_duplicate_pairs_hamming_le_4": len(near_dup_pairs),
        "integration_decision": (
            "DO NOT MERGE into FabriD V5 detection training. DME Fabric contains only 97 images, "
            "lacks bounding-box/polygon localization annotations, uses a partially incompatible taxonomy "
            "('broken thread' and 'damage' have no 1:1 FabriD mapping), and comes from a different webcam domain. "
            "Use DME Fabric strictly as an independent external cross-domain validation benchmark "
            "(binary defective vs non-defective + mapped hole/stain subset)."
        ),
        "records": records,
    }


def audit_and_split_fabrid(fabrid_root: Path, output_dataset_dir: Path, report_dir: Path, seed: int = 42) -> dict:
    """Audit FabriD V5 yolov11_annotated + original_data, deduplicate, and create leakage-free 80/10/10 splits."""
    yolo_root = fabrid_root / "yolov11_annotated"
    orig_root = fabrid_root / "original_data"

    # Count original_data folders for transparency
    orig_counts = {}
    if orig_root.is_dir():
        for d in sorted(orig_root.iterdir()):
            if d.is_dir():
                orig_counts[d.name] = sum(1 for f in d.iterdir() if f.is_file())

    records = []
    corrupted = []
    missing_labels = []
    label_stat_totals = Counter()
    dims_counter = Counter()
    raw_split_counts = Counter()
    md5_groups: dict[str, list[int]] = defaultdict(list)

    for split in ("train", "valid", "test"):
        img_dir = yolo_root / split / "images"
        lbl_dir = yolo_root / split / "labels"
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file():
                continue
            raw_split_counts[split] += 1
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                missing_labels.append(str(img_path))
                continue
            try:
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = im.size
                    arr = np.array(im)
            except Exception as e:
                corrupted.append({"file": str(img_path), "error": str(e)})
                continue

            boxes, lstats = parse_yolo_label_to_bboxes(lbl_path)
            for k, v in lstats.items():
                label_stat_totals[k] += v

            md5 = compute_md5(img_path)
            dh = compute_dhash(arr)
            dims_counter[f"{w}x{h}"] += 1
            source_group = extract_source_group(img_path.name)

            idx = len(records)
            md5_groups[md5].append(idx)
            records.append({
                "idx": idx,
                "raw_split": split,
                "filename": img_path.name,
                "img_path": str(img_path.resolve()),
                "lbl_path": str(lbl_path.resolve()),
                "width": w,
                "height": h,
                "md5": md5,
                "dhash": dh,
                "source_group": source_group,
                "boxes": boxes,
                "is_negative": len(boxes) == 0,
                "classes_present": sorted({b[0] for b in boxes}),
            })

    # Detect exact duplicates and perceptual near-duplicates (dHash hamming <= 3) via Union-Find
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # 1. Union by source_group (prevents Roboflow cross-split stem & multi-angle fabric leakage!)
    by_source: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_source[r["source_group"]].append(r["idx"])
    for idxs in by_source.values():
        for i in idxs[1:]:
            union(idxs[0], i)

    # 2. Union by exact MD5
    exact_dup_count = 0
    for idxs in md5_groups.values():
        if len(idxs) > 1:
            exact_dup_count += len(idxs) - 1
            for i in idxs[1:]:
                union(idxs[0], i)

    # 3. Union by perceptual dHash (hamming <= 3) using vectorized numpy bit-popcount
    dhash_arr = np.array([r["dhash"] for r in records], dtype=np.uint64)
    # Precompute popcount lookup table for 16-bit chunks
    pop16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
    near_dup_pairs = 0
    near_dup_to_drop: set[int] = set()
    for i in range(n):
        xor = dhash_arr[i + 1:] ^ dhash_arr[i]
        dists = (
            pop16[xor & 0xFFFF]
            + pop16[(xor >> 16) & 0xFFFF]
            + pop16[(xor >> 32) & 0xFFFF]
            + pop16[(xor >> 48) & 0xFFFF]
        )
        matches = np.where(dists <= 3)[0]
        for m in matches:
            j = i + 1 + int(m)
            near_dup_pairs += 1
            union(i, j)
            # If exact perceptual duplicate (hamming == 0) with same classes, mark redundant copy for deduplication
            if dists[m] == 0 and records[i]["classes_present"] == records[j]["classes_present"]:
                near_dup_to_drop.add(j)

    # Check raw Roboflow leakage across splits using our merged leakage clusters
    raw_cluster_splits: dict[int, set[str]] = defaultdict(set)
    for r in records:
        raw_cluster_splits[find(r["idx"])].add(r["raw_split"])
    leaked_clusters_in_raw = sum(1 for sp in raw_cluster_splits.values() if len(sp) > 1)

    # Filter out exact MD5 / zero-distance perceptual duplicates to create clean deduplicated pool
    seen_md5: set[str] = set()
    clean_records = []
    dropped_duplicates = []
    for r in records:
        if r["md5"] in seen_md5 or r["idx"] in near_dup_to_drop:
            dropped_duplicates.append(r["filename"])
            continue
        seen_md5.add(r["md5"])
        r["cluster_id"] = find(r["idx"])
        clean_records.append(r)

    # Stratified group-isolated split: 80% train, 10% val, 10% test
    clusters: dict[int, list[dict]] = defaultdict(list)
    for r in clean_records:
        clusters[r["cluster_id"]].append(r)

    rng = np.random.default_rng(seed)
    cluster_items = list(clusters.items())
    # Sort clusters by rarest class present (to guarantee balanced stratification across val/test)
    total_cls_counts = Counter()
    for r in clean_records:
        for b in r["boxes"]:
            total_cls_counts[b[0]] += 1

    def cluster_primary_stratum(items: list[dict]) -> str:
        cls_set = set()
        for it in items:
            cls_set.update(it["classes_present"])
        if not cls_set:
            return "negative"
        # Pick rarest class in cluster
        rarest = min(cls_set, key=lambda c: total_cls_counts[c])
        return f"cls_{rarest}"

    strata: dict[str, list[tuple[int, list[dict]]]] = defaultdict(list)
    for cid, items in cluster_items:
        strata[cluster_primary_stratum(items)].append((cid, items))

    split_assignments: dict[int, str] = {}
    split_counts = Counter()
    for stratum, clist in sorted(strata.items()):
        # Shuffle reproducibly within stratum
        perm = rng.permutation(len(clist))
        clist = [clist[k] for k in perm]
        total_imgs_stratum = sum(len(x[1]) for x in clist)
        target_test = max(1, int(round(total_imgs_stratum * 0.10)))
        target_val = max(1, int(round(total_imgs_stratum * 0.10)))
        cur_test, cur_val = 0, 0
        for cid, items in clist:
            if cur_test < target_test:
                split_assignments[cid] = "test"
                cur_test += len(items)
            elif cur_val < target_val:
                split_assignments[cid] = "val"
                cur_val += len(items)
            else:
                split_assignments[cid] = "train"
            split_counts[split_assignments[cid]] += len(items)

    # Verify zero cluster overlap across splits!
    verify_clusters: dict[str, set[int]] = defaultdict(set)
    for r in clean_records:
        sp = split_assignments[r["cluster_id"]]
        r["split"] = sp
        verify_clusters[sp].add(r["cluster_id"])
    assert not (verify_clusters["train"] & verify_clusters["val"]), "Leakage train/val!"
    assert not (verify_clusters["train"] & verify_clusters["test"]), "Leakage train/test!"
    assert not (verify_clusters["val"] & verify_clusters["test"]), "Leakage val/test!"

    # Materialize clean YOLO detection dataset on disk (reuse identical files if already copied)
    for sp in ("train", "val", "test"):
        (output_dataset_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (output_dataset_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    split_stats = {}
    all_box_areas = []
    box_areas_by_class: dict[str, list[float]] = defaultdict(list)

    for sp in ("train", "val", "test"):
        sp_recs = [r for r in clean_records if r["split"] == sp]
        sp_cls_imgs = Counter()
        sp_cls_inst = Counter()
        sp_neg = 0
        for r in sp_recs:
            dst_img = output_dataset_dir / "images" / sp / r["filename"]
            dst_lbl = output_dataset_dir / "labels" / sp / f"{Path(r['filename']).stem}.txt"
            if not dst_img.is_file():
                shutil.copy2(r["img_path"], dst_img)
            lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (c, cx, cy, bw, bh) in r["boxes"]]
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")

            if r["is_negative"]:
                sp_neg += 1
            for c in r["classes_present"]:
                sp_cls_imgs[CLASS_NAMES[c]] += 1
            for (c, cx, cy, bw, bh) in r["boxes"]:
                sp_cls_inst[CLASS_NAMES[c]] += 1
                area = bw * bh
                all_box_areas.append(area)
                box_areas_by_class[CLASS_NAMES[c]].append(area)

            manifest_rows.append({
                "split": sp,
                "filename": r["filename"],
                "raw_split": r["raw_split"],
                "source_group": r["source_group"],
                "cluster_id": r["cluster_id"],
                "width": r["width"],
                "height": r["height"],
                "num_boxes": len(r["boxes"]),
                "classes": ",".join(CLASS_NAMES[c] for c in r["classes_present"]) if r["classes_present"] else "defect_free",
                "md5": r["md5"],
            })

        split_stats[sp] = {
            "images": len(sp_recs),
            "pct": round(100.0 * len(sp_recs) / len(clean_records), 2),
            "unique_clusters": len(verify_clusters[sp]),
            "negative_images": sp_neg,
            "defective_images": len(sp_recs) - sp_neg,
            "class_image_counts": dict(sp_cls_imgs),
            "class_instance_counts": dict(sp_cls_inst),
        }

    # Write data.yaml for Ultralytics YOLO11
    yaml_content = (
        f"path: {output_dataset_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 4\n"
        f"names:\n"
        f"  0: needle_mark\n"
        f"  1: hole\n"
        f"  2: missing_yarn\n"
        f"  3: stain\n"
    )
    (output_dataset_dir / "data.yaml").write_text(yaml_content, encoding="utf-8")

    # Save split manifest CSV
    manifest_path = output_dataset_dir / "split_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # Generate Dataset Visualization Charts
    report_dir.mkdir(parents=True, exist_ok=True)
    _generate_audit_plots(split_stats, box_areas_by_class, clean_records, report_dir)

    return {
        "dataset": "FabriD V5 (Roboflow v10 — CC BY 4.0)",
        "source_url": "https://universe.roboflow.com/sabbir-ahmed-rony-s-workspace/febric-defect-detection-and-segm/dataset/10",
        "license": "CC BY 4.0",
        "original_data_folder_counts": orig_counts,
        "raw_annotated_total": len(records),
        "raw_split_counts": dict(raw_split_counts),
        "corrupted_images": len(corrupted),
        "missing_labels": len(missing_labels),
        "label_conversion_stats": dict(label_stat_totals),
        "dimensions_distribution": dict(dims_counter.most_common(10)),
        "exact_md5_duplicates_found": exact_dup_count,
        "near_duplicate_pairs_hamming_le_3": near_dup_pairs,
        "exact_or_zero_dhash_duplicates_removed": len(dropped_duplicates),
        "raw_roboflow_leaked_clusters_across_splits": leaked_clusters_in_raw,
        "clean_images_total": len(clean_records),
        "unique_source_clusters": len(clusters),
        "cross_split_leakage_after_resplit": 0,
        "split_stats": split_stats,
        "bbox_area_summary": {
            cls: {
                "count": len(vals),
                "median_area_pct": round(float(np.median(vals) * 100), 3),
                "p10_area_pct": round(float(np.percentile(vals, 10) * 100), 3),
                "p90_area_pct": round(float(np.percentile(vals, 90) * 100), 3),
            }
            for cls, vals in box_areas_by_class.items()
        },
        "prepared_dataset_dir": str(output_dataset_dir.resolve()),
        "manifest_csv": str(manifest_path.resolve()),
    }


def _generate_audit_plots(split_stats: dict, box_areas: dict, clean_records: list[dict], report_dir: Path) -> None:
    plt.style.use("dark_background")

    # 1. Class distribution across splits (instances)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="#070D1D")
    classes = list(CLASS_NAMES.values())
    x = np.arange(len(classes))
    w = 0.25
    colors_sp = {"train": "#06B6D4", "val": "#38BDF8", "test": "#818CF8"}
    for i, sp in enumerate(("train", "val", "test")):
        vals = [split_stats[sp]["class_instance_counts"].get(c, 0) for c in classes]
        axes[0].bar(x + (i - 1) * w, vals, width=w, label=sp.upper(), color=colors_sp[sp])
    axes[0].set_facecolor("#0E1525")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace("_", " ").title() for c in classes], rotation=15)
    axes[0].set_ylabel("Annotation Instances")
    axes[0].set_title("FabriD V5 — Class Instance Distribution by Split", color="#E2E8F0", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.2)

    # 2. Normalized Bounding Box Area Distribution (log scale)
    data_box = [[v * 100 for v in box_areas.get(c, [0.01])] for c in classes]
    bp = axes[1].boxplot(data_box, tick_labels=[c.replace("_", " ").title() for c in classes], patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#06B6D4", "#EF4444", "#3B82F6", "#10B981"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[1].set_facecolor("#0E1525")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Box Area (% of image, log scale)")
    axes[1].set_title("Defect Bounding-Box Relative Area by Class", color="#E2E8F0", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(report_dir / "dataset_distribution.png", dpi=150, facecolor="#070D1D")
    plt.close(fig)

    # 3. Annotated sample grid (2x4: 2 examples per class)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor="#070D1D")
    for col_idx, cls_id in enumerate(range(4)):
        samples = [r for r in clean_records if cls_id in r["classes_present"]][:2]
        for row_idx in range(2):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if row_idx < len(samples):
                rec = samples[row_idx]
                img = cv2.cvtColor(cv2.imread(rec["img_path"]), cv2.COLOR_BGR2RGB)
                h, w_img = img.shape[:2]
                for (c, cx, cy, bw, bh) in rec["boxes"]:
                    x1 = int((cx - bw / 2) * w_img)
                    y1 = int((cy - bh / 2) * h)
                    x2 = int((cx + bw / 2) * w_img)
                    y2 = int((cy + bh / 2) * h)
                    bgr = CLASS_COLORS_BGR[c]
                    rgb = (bgr[2], bgr[1], bgr[0])
                    cv2.rectangle(img, (x1, y1), (x2, y2), rgb, 2)
                    cv2.putText(img, CLASS_NAMES[c], (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rgb, 1)
                ax.imshow(img)
                ax.set_title(f"{CLASS_NAMES[cls_id]} ({len(rec['boxes'])} boxes)", color="#67E8F9", fontsize=10)
    plt.suptitle("FabriD V5 — Verified Ground-Truth Bounding Box Samples", color="#F8FAFC", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(report_dir / "sample_annotations_grid.png", dpi=140, facecolor="#070D1D")
    plt.close(fig)


def main():
    workspace = Path(__file__).resolve().parents[3]
    project_root = Path(__file__).resolve().parents[2]
    fabrid_root = workspace / "_extracted" / "fabrid_v5"
    dme_root = workspace / "_extracted" / "dme_fabric"
    prepared_dir = project_root / "data" / "prepared_fabrid_yolo"
    report_dir = project_root / "reports" / "dataset_audit"
    report_dir.mkdir(parents=True, exist_ok=True)

    print("Auditing DME Fabric dataset...")
    dme_audit = audit_dme_fabric(dme_root)
    (report_dir / "dme_audit.json").write_text(json.dumps(dme_audit, indent=2), encoding="utf-8")
    print(f"DME Fabric audited: {dme_audit['total_images']} images, classes={dme_audit['class_distribution']}")

    print("Auditing and preparing FabriD V5 dataset (leakage-free group split)...")
    fabrid_audit = audit_and_split_fabrid(fabrid_root, prepared_dir, report_dir, seed=42)
    (report_dir / "fabrid_audit.json").write_text(json.dumps(fabrid_audit, indent=2), encoding="utf-8")
    print("FabriD V5 audit & preparation complete!")
    print(json.dumps({
        "clean_images_total": fabrid_audit["clean_images_total"],
        "unique_source_clusters": fabrid_audit["unique_source_clusters"],
        "raw_leaked_clusters": fabrid_audit["raw_roboflow_leaked_clusters_across_splits"],
        "duplicates_removed": fabrid_audit["exact_or_zero_dhash_duplicates_removed"],
        "splits": {k: v["images"] for k, v in fabrid_audit["split_stats"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
