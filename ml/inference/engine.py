"""Reusable TextileGuard AI Inference Engine (ONNX Runtime & Ultralytics PyTorch)."""
from __future__ import annotations

import ast
import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image, ImageOps

from .decision_engine import DecisionRuleConfig, evaluate_quality_decision


@dataclass(frozen=True)
class DetectionResult:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": {
                "x1": round(self.x1, 2),
                "y1": round(self.y1, 2),
                "x2": round(self.x2, 2),
                "y2": round(self.y2, 2),
            },
        }


class DetectorBackend(Protocol):
    backend: str
    classes: list[str]
    input_size: int
    model_path: Path

    def predict(self, image_rgb: np.ndarray, conf: float = 0.25, iou: float = 0.6, max_det: int = 100) -> list[DetectionResult]: ...


def _letterbox(img: np.ndarray, size: int, auto: bool = False, stride: int = 32) -> tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = size - nw, size - nh
    if auto:
        dw, dh = dw % stride, dh % stride
    dw, dh = dw / 2, dh / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, float(left), float(top)


def _parse_names(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    try:
        d = ast.literal_eval(raw)
        return [str(d[k]) for k in sorted(d)] if isinstance(d, dict) else [str(x) for x in d]
    except (ValueError, SyntaxError):
        return None


def _parse_imgsz(raw: str | None) -> int | None:
    try:
        v = ast.literal_eval(raw) if raw else None
        return int(v[0] if isinstance(v, (list, tuple)) else v) if v else None
    except (ValueError, SyntaxError, TypeError):
        return None


class OnnxDetector:
    """Fast CPU/Edge YOLO11 inference via ONNX Runtime (supports static & dynamic shapes)."""

    backend = "onnxruntime"

    def __init__(self, model_path: Path, class_names: list[str] | None = None, input_size: int | None = None, threads: int | None = None):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        static = isinstance(shape[2], int) and isinstance(shape[3], int)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.input_size = int(shape[2]) if static else int(input_size or _parse_imgsz(meta.get("imgsz")) or 640)
        self.dynamic_shape = not static
        self._fp16 = "float16" in inp.type
        names = class_names or _parse_names(meta.get("names"))
        if not names:
            raise ValueError("Class names missing from ONNX metadata; provide class_names.json.")
        self.classes = list(names)

        side = self.input_size if static else 64
        probe = self.session.run(None, {self.input_name: np.zeros((1, 3, side, side), np.float16 if self._fp16 else np.float32)})[0]
        self._end2end = probe.ndim == 3 and probe.shape[-1] == 6 and probe.shape[1] != 4 + len(self.classes)
        if not self._end2end and (probe.ndim != 3 or probe.shape[1] != 4 + len(self.classes)):
            raise ValueError(f"Model output shape {probe.shape} incompatible with {len(self.classes)} classes.")

    def predict(self, image_rgb: np.ndarray, conf: float = 0.25, iou: float = 0.6, max_det: int = 100) -> list[DetectionResult]:
        h, w = image_rgb.shape[:2]
        boxed, r, dw, dh = _letterbox(image_rgb, self.input_size, auto=self.dynamic_shape)
        x = boxed.transpose(2, 0, 1)[None].astype(np.float16 if self._fp16 else np.float32) / 255.0
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0]
        out = np.asarray(out, dtype=np.float32)[0]
        if self._end2end:
            rows = out[out[:, 4] >= conf]
            boxes, scores, cls = rows[:, :4], rows[:, 4], rows[:, 5].astype(int)
        else:
            pred = out.T
            scores_all = pred[:, 4:]
            cls = scores_all.argmax(1)
            scores = scores_all[np.arange(len(pred)), cls]
            keep = scores >= conf
            pred, scores, cls = pred[keep], scores[keep], cls[keep]
            boxes = np.stack(
                [pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2, pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2],
                axis=1,
            )
            boxes, scores, cls = self._nms(boxes, scores, cls, iou)

        dets: list[DetectionResult] = []
        for b, s, c in zip(boxes[:max_det], scores[:max_det], cls[:max_det]):
            x1, y1 = float(np.clip((b[0] - dw) / r, 0, w)), float(np.clip((b[1] - dh) / r, 0, h))
            x2, y2 = float(np.clip((b[2] - dw) / r, 0, w)), float(np.clip((b[3] - dh) / r, 0, h))
            if x2 - x1 < 1 or y2 - y1 < 1 or not (0 <= int(c) < len(self.classes)):
                continue
            dets.append(DetectionResult(int(c), self.classes[int(c)], float(s), x1, y1, x2, y2))
        return sorted(dets, key=lambda d: -d.confidence)

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray, iou: float):
        if len(boxes) == 0:
            return boxes, scores, cls
        order = []
        for c in np.unique(cls):
            idx = np.where(cls == c)[0]
            xywh = [
                [float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2] - boxes[i, 0]), float(boxes[i, 3] - boxes[i, 1])]
                for i in idx
            ]
            kept = cv2.dnn.NMSBoxes(xywh, [float(scores[i]) for i in idx], 0.0, float(iou))
            order += [int(idx[k]) for k in np.array(kept).reshape(-1)]
        order = sorted(order, key=lambda i: -scores[i])
        return boxes[order], scores[order], cls[order]


class UltralyticsDetector:
    """Direct PyTorch YOLO11 checkpoint inference."""

    backend = "ultralytics"

    def __init__(self, model_path: Path, input_size: int = 640, device: str = "cpu"):
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        self.model = YOLO(str(self.model_path))
        self.classes = [self.model.names[i] for i in sorted(self.model.names)]
        self.input_size = input_size
        self.device = device
        self._lock = threading.Lock()

    def predict(self, image_rgb: np.ndarray, conf: float = 0.25, iou: float = 0.6, max_det: int = 100) -> list[DetectionResult]:
        with self._lock:
            res = self.model.predict(
                image_rgb[:, :, ::-1],
                conf=conf,
                iou=iou,
                imgsz=self.input_size,
                max_det=max_det,
                device=self.device,
                verbose=False,
            )[0]
        b = res.boxes
        dets = [
            DetectionResult(int(c), self.classes[int(c)], float(s), *map(float, xy))
            for xy, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())
        ]
        return sorted(dets, key=lambda d: -d.confidence)


PALETTE_RGB = {
    "needle_mark": (34, 211, 238),   # Electric cyan
    "hole": (244, 63, 94),           # Rose/red
    "missing_yarn": (251, 191, 36),  # Amber
    "stain": (167, 139, 250),        # Violet
}


def draw_detections(image_rgb: np.ndarray, detections: list[DetectionResult]) -> np.ndarray:
    """Draw clean high-contrast industrial bounding boxes and labels onto an RGB image."""
    out = image_rgb.copy()
    h, w = out.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.45, min(h, w) / 1100.0)
    for det in detections:
        color = PALETTE_RGB.get(det.class_name, (34, 211, 238))
        x1, y1, x2, y2 = int(round(det.x1)), int(round(det.y1)), int(round(det.x2)), int(round(det.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{det.class_name.replace('_', ' ')} {det.confidence * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        ty1 = max(0, y1 - th - baseline - 6)
        cv2.rectangle(out, (x1, ty1), (min(w, x1 + tw + 8), ty1 + th + baseline + 6), color, -1)
        cv2.putText(out, label, (x1 + 4, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (8, 13, 24), max(1, thickness - 1), cv2.LINE_AA)
    return out


class TextileInferenceEngine:
    """High-level reusable inference engine used by Backend API, CLI, and AI Agent."""

    def __init__(self, model_dir: Path, backend: str = "auto", input_size: int | None = None, device: str = "cpu"):
        self.model_dir = Path(model_dir)
        self.metrics = self._load_json(self.model_dir / "model_metrics.json") or {}
        self.class_names = self._load_classes()
        resolved_imgsz = input_size or int(self.metrics.get("imgsz", 640))

        model_path = self._find_model(backend)
        if model_path is None:
            raise FileNotFoundError(f"No model file (best.onnx / best.pt) found in {self.model_dir}")

        if model_path.suffix == ".onnx":
            self.detector: DetectorBackend = OnnxDetector(model_path, class_names=self.class_names, input_size=resolved_imgsz)
        else:
            self.detector = UltralyticsDetector(model_path, input_size=resolved_imgsz, device=device)

        self.model_path = model_path
        self.sha256 = self._sha256(model_path)
        op = self.metrics.get("operating_point", {})
        self.default_confidence = float(op.get("confidence", 0.25))
        self.default_iou = 0.60
        self.per_class_thresholds = self._load_json(self.model_dir / "per_class_thresholds.json") or {}

    def _load_json(self, path: Path) -> dict | None:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _load_classes(self) -> list[str] | None:
        p = self.model_dir / "class_names.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return [str(d[k]) for k in sorted(d, key=int)]
            return [str(x) for x in d]
        return None

    def _find_model(self, backend: str) -> Path | None:
        order = {"auto": ["best.onnx", "best.pt"], "onnx": ["best.onnx"], "ultralytics": ["best.pt"]}[backend]
        for fname in order:
            p = self.model_dir / fname
            if p.is_file():
                return p
        return None

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    @property
    def classes(self) -> list[str]:
        return self.detector.classes

    def model_info(self) -> dict[str, Any]:
        return {
            "name": self.metrics.get("model", "yolo11n"),
            "version": self.metrics.get("version", self.metrics.get("generated_utc", "local")),
            "backend": self.detector.backend,
            "file_name": self.model_path.name,
            "file_size_mb": round(self.model_path.stat().st_size / (1024 * 1024), 2),
            "sha256": self.sha256,
            "classes": self.detector.classes,
            "input_size": self.detector.input_size,
            "default_confidence": self.default_confidence,
            "default_confidence_validated": "operating_point" in self.metrics,
            "validation_metrics": self.metrics.get("validation"),
            "test_metrics": self.metrics.get("test"),
            "per_class_test": (self.metrics.get("test") or {}).get("per_class"),
            "training": self.metrics.get("training"),
            "dataset": self.metrics.get("dataset", "FabriD V5 (CC BY 4.0)"),
            "source": str(self.model_dir / "model_metrics.json"),
        }

    def _predict_sahi_tiled(self, image_rgb: np.ndarray, conf: float, iou: float, overlap: float = 0.25) -> list[DetectionResult]:
        """Full-frame + 2x2 overlapping tiled inference fused via class-aware NMS for tiny defects."""
        h, w = image_rgb.shape[:2]
        all_dets: list[DetectionResult] = list(self.detector.predict(image_rgb, conf=conf, iou=iou))
        tw = int(w * (0.5 + overlap / 2.0))
        th = int(h * (0.5 + overlap / 2.0))
        for y0 in (0, max(0, h - th)):
            for x0 in (0, max(0, w - tw)):
                crop = image_rgb[y0 : y0 + th, x0 : x0 + tw]
                if crop.shape[0] < 32 or crop.shape[1] < 32:
                    continue
                for d in self.detector.predict(crop, conf=conf, iou=iou):
                    all_dets.append(
                        DetectionResult(
                            class_id=d.class_id,
                            class_name=d.class_name,
                            confidence=d.confidence,
                            x1=float(np.clip(d.x1 + x0, 0, w)),
                            y1=float(np.clip(d.y1 + y0, 0, h)),
                            x2=float(np.clip(d.x2 + x0, 0, w)),
                            y2=float(np.clip(d.y2 + y0, 0, h)),
                        )
                    )
        if not all_dets:
            return []
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in all_dets], dtype=np.float32)
        scores = np.array([d.confidence for d in all_dets], dtype=np.float32)
        cls_ids = np.array([d.class_id for d in all_dets], dtype=np.int32)
        kept_indices: list[int] = []
        for c in np.unique(cls_ids):
            idx = np.where(cls_ids == c)[0]
            xywh = [[float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2] - boxes[i, 0]), float(boxes[i, 3] - boxes[i, 1])] for i in idx]
            k = cv2.dnn.NMSBoxes(xywh, [float(scores[i]) for i in idx], 0.0, float(iou))
            kept_indices += [int(idx[j]) for j in np.array(k).reshape(-1)]
        return sorted([all_dets[i] for i in kept_indices], key=lambda d: -d.confidence)

    def inspect_rgb(
        self,
        image_rgb: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        decision_config: DecisionRuleConfig | None = None,
        mode: str = "standard",
    ) -> dict[str, Any]:
        if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Input image must be a valid HxWx3 RGB numpy array.")
        c = self.default_confidence if conf is None else float(conf)
        i = self.default_iou if iou is None else float(iou)
        t0 = time.perf_counter()
        if mode == "high_precision":
            raw_min = min(c, 0.14)
            dets = self._predict_sahi_tiled(image_rgb, conf=raw_min, iou=min(i, 0.55))
            pc_map = self.per_class_thresholds.get("high_precision_sahi", {})
            if conf is None and pc_map:
                dets = [d for d in dets if d.confidence >= float(pc_map.get(d.class_name, c))]
            else:
                dets = [d for d in dets if d.confidence >= c]
        else:
            pc_map = self.per_class_thresholds.get("standard", {})
            if conf is None and pc_map:
                min_t = min(float(v) for v in pc_map.values())
                raw = self.detector.predict(image_rgb, conf=min_t, iou=i)
                dets = [d for d in raw if d.confidence >= float(pc_map.get(d.class_name, c))]
            else:
                dets = self.detector.predict(image_rgb, conf=c, iou=i)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        det_dicts = [d.to_dict() for d in dets]
        class_counts: dict[str, int] = {}
        for d in dets:
            class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
        decision = evaluate_quality_decision(det_dicts, confidence_threshold=c, status="completed", config=decision_config)
        return {
            "status": "completed",
            "mode": mode,
            "outcome": "defects_detected" if dets else "no_defects_detected",
            "image_width": int(image_rgb.shape[1]),
            "image_height": int(image_rgb.shape[0]),
            "confidence_threshold": c,
            "iou_threshold": i,
            "inference_ms": elapsed_ms,
            "detection_count": len(dets),
            "class_counts": class_counts,
            "detections": det_dicts,
            "raw_detections": dets,
            "decision": decision.to_dict(),
        }

    def inspect_file(self, image_path: str | Path, conf: float | None = None, iou: float | None = None) -> dict[str, Any]:
        p = Path(image_path)
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.array(im)
        res = self.inspect_rgb(rgb, conf=conf, iou=iou)
        res["filename"] = p.name
        res.pop("raw_detections", None)
        return res

    def inspect_batch_files(self, image_paths: list[str | Path], conf: float | None = None, iou: float | None = None) -> dict[str, Any]:
        items, failures = [], []
        for p in image_paths:
            try:
                items.append(self.inspect_file(p, conf=conf, iou=iou))
            except Exception as e:
                failures.append({"path": str(p), "error": str(e)})
        return {"total": len(image_paths), "succeeded": len(items), "failed": len(failures), "items": items, "failures": failures}
