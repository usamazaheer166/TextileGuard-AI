# TextileGuard AI — Quality Decision Support & Escalation Policy

## Purpose
TextileGuard AI provides a transparent, **project-defined configurable decision-support engine** with three possible recommendations: **PASS**, **REVIEW**, and **REJECT**.

> **Important disclaimer**: These thresholds and rules are configurable project defaults for academic demonstration and decision-support workflows. They do **not** represent universal textile-industry standards (such as customer-specific 4-point or 10-point inspection contracts) and do not certify fabric as defect-free.

## Default Severity Classification (Configurable)
1. **High-Severity Structural Defects**:
   - `hole`: Structural breach in fabric continuity. A single high-confidence detection (`confidence >= 0.45`) triggers **REJECT** by default; lower-confidence detections (`< 0.45`) trigger **REVIEW** for human verification.
2. **Medium-Severity Linear / Surface Defects**:
   - `missing_yarn` and `stain`: A single moderate-confidence detection triggers **REVIEW**. Multiple detections (`>= 3` total defects or `>= 2` high-confidence detections) escalate to **REJECT**.
3. **Fine / Clustered Defects**:
   - `needle_mark`: Because needle marks often appear in clusters and small marks have higher model uncertainty, 1–3 moderate detections trigger **REVIEW**, while high-density clusters (`>= 5` detections or high-confidence severity score above threshold) escalate to **REJECT**.

## Uncertainty & Human-in-the-Loop Escalation
- Any detection whose confidence lies in the uncertainty band (`default_threshold` up to `default_threshold + 0.12`) is flagged as **borderline uncertainty**, automatically routing the inspection to **REVIEW** even if counts are low.
- **Zero detections** produces a **PASS** recommendation *only* as "No defects detected at the configured confidence threshold — routine sampling verification still applies," never as a guarantee of zero defects.
- Quality operators can inspect the annotated image, add notes, and **manually override** any recommendation (`PASS`, `REVIEW`, or `REJECT`) with a logged override reason for full auditability.

## Interpreting Confidence Scores
- A confidence score (0%–100%) represents the object detector's internal score for an individual candidate bounding box, **not** the overall accuracy of the model and **not** a calibrated probability of fabric defectiveness.
- Increasing the confidence threshold reduces false positives (false alarms) but increases false negatives (missed defects). Lowering the threshold catches more subtle defects at the cost of extra human review load.
