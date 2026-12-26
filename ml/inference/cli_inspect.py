"""TextileGuard AI — Standalone CLI Inference Script.

Usage:
    python ml/inference/cli_inspect.py --image path/to/fabric.jpg --model-dir models/active --out annotated.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference import TextileInferenceEngine, draw_detections


def main():
    p = argparse.ArgumentParser(description="Run TextileGuard AI fabric defect detection on an image or folder.")
    p.add_argument("--image", required=True, help="Path to fabric image or folder of images")
    p.add_argument("--model-dir", default=str(PROJECT_ROOT / "models" / "active"), help="Directory containing best.onnx / best.pt")
    p.add_argument("--backend", default="auto", choices=["auto", "onnx", "ultralytics"])
    p.add_argument("--conf", type=float, default=None, help="Override confidence threshold")
    p.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold")
    p.add_argument("--out", default=None, help="Optional output path to save annotated JPEG (single image mode)")
    args = p.parse_args()

    engine = TextileInferenceEngine(Path(args.model_dir), backend=args.backend)
    target = Path(args.image)

    if target.is_dir():
        imgs = [f for f in sorted(target.iterdir()) if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}]
        res = engine.inspect_batch_files(imgs, conf=args.conf, iou=args.iou)
        print(json.dumps(res, indent=2))
        return

    with Image.open(target) as im:
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    res = engine.inspect_rgb(rgb, conf=args.conf, iou=args.iou)
    raw_dets = res.pop("raw_detections", [])
    res["filename"] = target.name
    if args.out:
        ann = draw_detections(rgb, raw_dets)
        cv2.imwrite(args.out, cv2.cvtColor(ann, cv2.COLOR_RGB2BGR))
        res["annotated_output"] = str(Path(args.out).resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
