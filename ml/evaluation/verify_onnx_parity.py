"""Standalone ONNX vs. PyTorch Output Consistency Verifier."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference.engine import OnnxDetector, UltralyticsDetector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=str(PROJECT_ROOT / "models" / "active"))
    p.add_argument("--images-dir", default=str(PROJECT_ROOT / "data" / "prepared_fabrid_yolo" / "images" / "test"))
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()

    mdir = Path(args.model_dir)
    pt = mdir / "best.pt"
    ox = mdir / "best.onnx"
    assert pt.is_file() and ox.is_file(), f"Both best.pt and best.onnx must exist in {mdir}"

    meta = json.loads((mdir / "model_metrics.json").read_text(encoding="utf-8")) if (mdir / "model_metrics.json").is_file() else {}
    imgsz = int(meta.get("imgsz", 640))

    pt_det = UltralyticsDetector(pt, input_size=imgsz, device="cpu")
    ox_det = OnnxDetector(ox, class_names=pt_det.classes, input_size=imgsz)

    imgs = sorted(Path(args.images_dir).glob("*"))[: args.limit]
    rows = []
    for ip in imgs:
        rgb = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        d_pt = pt_det.predict(rgb, conf=0.25, iou=0.6)
        d_ox = ox_det.predict(rgb, conf=0.25, iou=0.6)
        top_diff = abs(d_pt[0].confidence - d_ox[0].confidence) if (d_pt and d_ox) else 0.0
        rows.append({
            "image": ip.name,
            "pt_count": len(d_pt),
            "onnx_count": len(d_ox),
            "top_conf_diff": round(top_diff, 5),
        })
    print(json.dumps({"model_dir": str(mdir), "imgsz": imgsz, "samples_checked": len(rows), "results": rows}, indent=2))


if __name__ == "__main__":
    main()
