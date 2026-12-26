from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..models import BatchJob, Inspection

NAVY = colors.HexColor("#070D1D")
CYAN = colors.HexColor("#0891B2")
SLATE = colors.HexColor("#475569")
RISKY = ("=", "+", "-", "@", "\t", "\r")


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


def csv_safe(v):
    return "'" + v if isinstance(v, str) and v.startswith(RISKY) else v


def _csv(rows: list[list], header: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        w.writerow([csv_safe(c) for c in r])
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def inspections_csv(items: list[Inspection], with_owner: bool = False) -> bytes:
    header = [
        "inspection_id", "created_at", "filename", "status", "outcome",
        "recommendation", "manual_override", "severity_score",
        "confidence_threshold", "detection_count", "defect_class", "confidence",
        "x1", "y1", "x2", "y2", "image_width", "image_height", "model_version", "saved",
    ] + (["owner_email"] if with_owner else [])
    rows = []
    for i in items:
        outcome = "failed" if i.status == "failed" else ("defects_detected" if i.detection_count else "no_defects_detected")
        base = [
            str(i.id), i.created_at.isoformat(), i.original_filename, i.status, outcome,
            i.decision_recommendation, i.decision_override or "", round(float(i.decision_severity_score or 0), 3),
            i.confidence_threshold, i.detection_count,
        ]
        tail = [i.image_width, i.image_height, i.model_version.version if i.model_version else "", i.is_saved] + ([i.user.email] if with_owner else [])
        if i.detections:
            for d in i.detections:
                rows.append(base + [d.class_name, round(d.confidence, 4), round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)] + tail)
        else:
            rows.append(base + ["", "", "", "", "", ""] + tail)
    return _csv(rows, header)


def batch_excel(batch: BatchJob, items: list[Inspection]) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Batch Summary"
    header_fill = PatternFill(start_color="070D1D", end_color="070D1D", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)

    ws.append(["TextileGuard AI — Batch Quality Inspection Export"])
    ws["A1"].font = Font(size=14, bold=True, color="0891B2")
    ws.append(["Batch ID", str(batch.id)])
    ws.append(["Batch Name", batch.name])
    ws.append(["Created UTC", batch.created_at.isoformat()])
    ws.append(["Total Files", batch.total_files])
    ws.append(["Succeeded", batch.succeeded_files])
    ws.append(["Failed", batch.failed_files])
    ws.append(["Total Defects", batch.total_defects])
    ws.append([])

    cols = ["Inspection ID", "Filename", "Status", "Detections", "Recommendation", "Override", "Severity Score", "Inference (ms)", "Classes Detected"]
    ws.append(cols)
    for cell in ws[ws.max_row]:
        cell.fill = header_fill
        cell.font = header_font

    for i in items:
        cls_summary = ", ".join(f"{d.class_name} ({d.confidence*100:.0f}%)" for d in i.detections) or "None"
        ws.append([
            str(i.id), csv_safe(i.original_filename), i.status, i.detection_count,
            (i.decision_recommendation or "review").upper(),
            (i.decision_override or "").upper(),
            round(float(i.decision_severity_score or 0), 3),
            round(float(i.inference_ms or 0), 1),
            cls_summary,
        ])

    for col in ws.columns:
        max_len = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 48)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def activity_csv(logs) -> bytes:
    return _csv(
        [[l.id, l.created_at.isoformat(), l.user.email if l.user else "", l.action, l.entity_type or "", l.entity_id or "", l.ip or "", str(l.details or "")] for l in logs],
        ["id", "created_at", "user_email", "action", "entity_type", "entity_id", "ip", "details"],
    )


def _styles():
    ss = getSampleStyleSheet()
    return {
        "brand": ParagraphStyle("brand", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=10, textColor=CYAN, spaceAfter=2),
        "h1": ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=19, textColor=NAVY, alignment=0, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=NAVY, spaceBefore=10, spaceAfter=4),
        "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.2, leading=13),
        "small": ParagraphStyle("s", parent=ss["BodyText"], fontSize=8, leading=10.5, textColor=SLATE),
    }


def _table(data, widths):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _disclaimer(model_info: dict | None) -> list:
    st = _styles()
    text = (
        "Decision recommendations (Pass / Review / Reject) are project-defined configurable guidelines, not universal textile-industry "
        "standards or certifications. Confidence scores reflect per-box model scores on FabriD V5-trained weights, not overall accuracy."
    )
    tm = (model_info or {}).get("test_metrics")
    if tm:
        text += (
            f" Held-out FabriD V5 test metrics: Precision {tm.get('precision', 0)*100:.1f}%, "
            f"Recall {tm.get('recall', 0)*100:.1f}%, mAP@0.5 {tm.get('map50', 0)*100:.1f}%, "
            f"mAP@0.5:0.95 {tm.get('map50_95', 0)*100:.1f}%."
        )
    return [Spacer(1, 8), Paragraph("Transparency & Limitations", st["h2"]), Paragraph(text, st["small"])]


def inspection_pdf(i: Inspection, annotated: bytes | None, model_info: dict | None) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=15 * mm, title=f"TextileGuard Inspection {i.id}")

    eff = (i.decision_override or i.decision_recommendation or "review").upper()
    banner_colors = {
        "PASS": colors.HexColor("#0F766E"),
        "REVIEW": colors.HexColor("#B45309"),
        "REJECT": colors.HexColor("#B91C1C"),
    }
    bg = colors.HexColor("#B91C1C") if i.status == "failed" else banner_colors.get(eff, CYAN)
    banner_txt = (
        f"QUALITY RECOMMENDATION: {eff} · {i.detection_count} defect(s) detected"
        if i.status == "completed"
        else "ANALYSIS FAILED — Manual verification required"
    )
    if i.decision_override:
        banner_txt += f" (Manually Overridden from {(i.decision_recommendation or 'review').upper()})"

    story = [
        Paragraph("TEXTILEGUARD AI · INTELLIGENT FABRIC QUALITY PLATFORM", st["brand"]),
        Paragraph("Automated Fabric Inspection Report", st["h1"]),
        Paragraph(f"Inspection ID: {i.id} · Timestamp: {i.created_at.strftime('%Y-%m-%d %H:%M UTC')} · Inspector: {i.user.full_name} ({i.user.email})", st["small"]),
        Spacer(1, 7),
    ]
    b = Table([[Paragraph(f"<font color='white'><b>{banner_txt}</b></font>", st["p"])]], colWidths=[174 * mm])
    b.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [b, Spacer(1, 8)]

    mv = i.model_version
    meta = [
        ["Sample File", i.original_filename],
        ["Resolution", f"{i.image_width} × {i.image_height} px" if i.image_width else "—"],
        ["Thresholds", f"Confidence ≥ {i.confidence_threshold:.2f} · NMS IoU {i.iou_threshold:.2f}"],
        ["Severity Score", f"{float(i.decision_severity_score or 0):.2f}"],
        ["Model Version", f"{mv.name} ({mv.version}) · {mv.backend} · sha256 {mv.sha256[:12]}…" if mv else "—"],
        ["Inference Latency", f"{i.inference_ms:.1f} ms" if i.inference_ms is not None else "—"],
    ]
    t = Table(meta, colWidths=[42 * mm, 132 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), SLATE), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#E2E8F0"))]))
    story += [t, Spacer(1, 8)]

    # Decision Explanation
    story.append(Paragraph("Decision Engine Explanation", st["h2"]))
    for reason in (i.decision_reasons or ["No rule details recorded."]):
        story.append(Paragraph(f"• {str(reason).replace('<', '&lt;')}", st["p"]))
    if i.decision_override:
        story.append(Paragraph(f"• <b>Manual Override ({i.decision_override.upper()})</b>: {(i.decision_override_reason or 'No reason specified').replace('<', '&lt;')}", st["p"]))

    if annotated and i.status == "completed":
        from PIL import Image as PI
        w, h = PI.open(io.BytesIO(annotated)).size
        scale = min(174 * mm / w, 84 * mm / h)
        story += [Paragraph("Annotated Fabric Preview", st["h2"]), RLImage(io.BytesIO(annotated), width=w * scale, height=h * scale)]

    if i.detections:
        rows = [["#", "Defect Class", "Confidence", "x1", "y1", "x2", "y2"]] + [
            [n + 1, pretty(d.class_name), f"{d.confidence*100:.1f}%", f"{d.x1:.0f}", f"{d.y1:.0f}", f"{d.x2:.0f}", f"{d.y2:.0f}"]
            for n, d in enumerate(i.detections)
        ]
        story += [Paragraph("Detected Defects (Pixel Coordinates)", st["h2"]), _table(rows, [10 * mm, 48 * mm, 30 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm])]

    if i.notes:
        story += [Paragraph("Inspector Notes", st["h2"]), Paragraph(i.notes.replace("<", "&lt;"), st["p"])]

    story += _disclaimer(model_info)
    doc.build(story)
    return buf.getvalue()


def summary_pdf(stats: dict, title: str, period: str, model_info: dict | None) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=15 * mm, title=title)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story = [
        Paragraph("TEXTILEGUARD AI · ANALYTICS & QUALITY SUMMARY", st["brand"]),
        Paragraph(f"TextileGuard AI — {title}", st["h1"]),
        Paragraph(f"{period} · Generated {now_str}", st["small"]),
        Spacer(1, 8),
    ]
    dec = stats.get("decision_distribution", {})
    kv = [
        ["Saved Inspections", stats["inspections"]],
        ["With Detected Defects", stats["inspections_with_defects"]],
        ["No Defects Detected", stats["inspections_without_defects"]],
        ["Total Defects Counted", stats["defects_detected"]],
        ["Decision Split (Pass / Review / Reject)", f"{dec.get('pass', 0)} / {dec.get('review', 0)} / {dec.get('reject', 0)}"],
        ["Avg Inference Latency", f"{stats['average_inference_ms']} ms" if stats.get("average_inference_ms") else "—"],
    ]
    t = Table(kv, colWidths=[76 * mm, 60 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9.5), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#E2E8F0"))]))
    story.append(t)

    if stats.get("defect_distribution"):
        rows = [["Defect Class", "Count", "Mean Confidence"]] + [
            [pretty(d["class_name"]), d["count"], f"{d['average_confidence']*100:.1f}%"]
            for d in stats["defect_distribution"]
        ]
        story += [Paragraph("Defect Class Distribution", st["h2"]), _table(rows, [74 * mm, 30 * mm, 40 * mm])]

    if stats.get("trend"):
        rows = [["Date", "Inspections", "Defects"]] + [[d["date"], d["inspections"], d["defects"]] for d in stats["trend"][-31:]]
        story += [Paragraph("Inspection Trend (Recent Days)", st["h2"]), _table(rows, [54 * mm, 45 * mm, 45 * mm])]

    story += _disclaimer(model_info)
    doc.build(story)
    return buf.getvalue()
