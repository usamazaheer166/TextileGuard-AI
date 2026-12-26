"""TextileGuard AI — Configurable Quality Decision-Support Engine.

Produces transparent, auditable Pass / Review / Reject recommendations based on
project-defined configurable severity rules, confidence scores, detection counts,
and uncertainty bands. Never claims universal textile-industry certification.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DecisionRuleConfig:
    high_severity_classes: tuple[str, ...] = ("hole",)
    medium_severity_classes: tuple[str, ...] = ("missing_yarn", "stain")
    low_severity_classes: tuple[str, ...] = ("needle_mark",)
    reject_high_conf: float = 0.45
    reject_total_defects: int = 3
    reject_needle_mark_count: int = 5
    reject_severity_score: float = 3.0
    uncertainty_margin: float = 0.12
    class_weights: dict[str, float] = field(default_factory=lambda: {
        "hole": 2.5,
        "missing_yarn": 1.4,
        "stain": 1.2,
        "needle_mark": 0.7,
    })

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QualityDecision:
    recommendation: str  # "pass" | "review" | "reject"
    severity_score: float
    reasons: list[str]
    uncertain_detections: int
    class_breakdown: dict[str, int]
    rules_applied: dict[str, Any]
    disclaimer: str = (
        "Project-defined configurable decision support — not a universal textile-industry standard "
        "or certification of defect-free fabric."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_quality_decision(
    detections: list[dict[str, Any]],
    confidence_threshold: float = 0.25,
    status: str = "completed",
    config: DecisionRuleConfig | None = None,
) -> QualityDecision:
    """Compute a transparent Pass / Review / Reject decision from model detections."""
    cfg = config or DecisionRuleConfig()

    if status != "completed":
        return QualityDecision(
            recommendation="review",
            severity_score=0.0,
            reasons=["Inference failed; manual visual inspection is required before disposition."],
            uncertain_detections=0,
            class_breakdown={},
            rules_applied=cfg.to_dict(),
        )

    if not detections:
        return QualityDecision(
            recommendation="pass",
            severity_score=0.0,
            reasons=[
                f"No defects detected above the configured confidence threshold ({confidence_threshold:.2f}).",
                "Routine human sampling verification is still recommended because small defects may be missed.",
            ],
            uncertain_detections=0,
            class_breakdown={},
            rules_applied=cfg.to_dict(),
        )

    class_counts: dict[str, int] = {}
    reasons: list[str] = []
    severity_score = 0.0
    uncertain_count = 0
    reject_triggered = False

    uncertainty_ceiling = min(0.95, confidence_threshold + cfg.uncertainty_margin)

    for det in detections:
        cls_name = str(det.get("class_name", "unknown"))
        conf = float(det.get("confidence", 0.0))
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        weight = cfg.class_weights.get(cls_name, 1.0)
        severity_score += weight * max(conf, 0.25)

        if conf < uncertainty_ceiling:
            uncertain_count += 1

        if cls_name in cfg.high_severity_classes and conf >= cfg.reject_high_conf:
            reject_triggered = True
            reasons.append(
                f"High-severity defect '{cls_name}' detected at {conf * 100:.1f}% confidence "
                f"(>= {cfg.reject_high_conf * 100:.0f}% reject threshold)."
            )

    total_defects = len(detections)
    if total_defects >= cfg.reject_total_defects and any(
        c in cfg.high_severity_classes or c in cfg.medium_severity_classes for c in class_counts
    ):
        reject_triggered = True
        reasons.append(
            f"Multiple structural/surface defects detected ({total_defects} total >= {cfg.reject_total_defects} reject limit)."
        )

    if class_counts.get("needle_mark", 0) >= cfg.reject_needle_mark_count:
        reject_triggered = True
        reasons.append(
            f"High-density needle mark cluster detected ({class_counts['needle_mark']} >= {cfg.reject_needle_mark_count})."
        )

    if severity_score >= cfg.reject_severity_score:
        reject_triggered = True
        reasons.append(
            f"Composite weighted severity score ({severity_score:.2f}) reached rejection threshold ({cfg.reject_severity_score:.2f})."
        )

    if reject_triggered:
        recommendation = "reject"
    else:
        recommendation = "review"
        summary_classes = ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in class_counts.items())
        reasons.append(
            f"Detected {total_defects} defect(s) [{summary_classes}] below auto-reject limits; escalated for human QA review."
        )

    if uncertain_count > 0:
        reasons.append(
            f"{uncertain_count} detection(s) fell within the borderline uncertainty band "
            f"({confidence_threshold * 100:.0f}%–{uncertainty_ceiling * 100:.0f}% confidence)."
        )

    # Deduplicate reasons while preserving order
    dedup_reasons = list(dict.fromkeys(reasons))

    return QualityDecision(
        recommendation=recommendation,
        severity_score=round(severity_score, 3),
        reasons=dedup_reasons,
        uncertain_detections=uncertain_count,
        class_breakdown=class_counts,
        rules_applied=cfg.to_dict(),
    )
