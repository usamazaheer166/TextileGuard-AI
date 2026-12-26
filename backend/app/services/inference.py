from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from ml.inference import DecisionRuleConfig, DetectionResult, TextileInferenceEngine

from ..core.config import Settings

log = logging.getLogger("textileguard.inference")


class InferenceService:
    def __init__(self, engine: TextileInferenceEngine, settings: Settings):
        self.engine = engine
        self.default_conf = settings.default_confidence if settings.default_confidence is not None else engine.default_confidence
        self.nms_iou = settings.nms_iou
        self._sem = threading.Semaphore(settings.max_concurrent_inferences)
        self.info = engine.model_info()
        self.info["default_confidence"] = self.default_conf

    @property
    def classes(self) -> list[str]:
        return self.engine.classes

    def predict(
        self,
        image_rgb: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        decision_config: DecisionRuleConfig | None = None,
        mode: str = "standard",
    ) -> dict:
        c = self.default_conf if conf is None else float(conf)
        i = self.nms_iou if iou is None else float(iou)
        with self._sem:
            return self.engine.inspect_rgb(image_rgb, conf=c, iou=i, decision_config=decision_config, mode=mode)


def load_inference_service(settings: Settings) -> InferenceService | None:
    model_dir = Path(settings.model_dir)
    if not model_dir.is_dir() or not any((model_dir / f).is_file() for f in ("best.onnx", "best.pt")):
        # Fallback to stage2_reference or yolo11n_trained if active hasn't been populated yet
        for fallback in ("yolo11n_trained", "stage2_reference"):
            cand = model_dir.parent / fallback
            if cand.is_dir() and any((cand / f).is_file() for f in ("best.onnx", "best.pt")):
                model_dir = cand
                break
    try:
        engine = TextileInferenceEngine(model_dir, backend=settings.model_backend)
        log.info("Loaded inference engine from %s (%s)", engine.model_path, engine.detector.backend)
        return InferenceService(engine, settings)
    except Exception as e:
        log.error("Failed to load inference model from %s: %s", model_dir, e)
        if settings.model_required:
            raise
        return None
