# TextileGuard AI — Model Limitations, Dataset Lineage & Best Practices

## Training Data Lineage
- **Primary Dataset**: FabriD V5 (Roboflow Universe v10, CC BY 4.0 license). Contains 3,166 raw annotated images across 4 defect classes (`needle_mark`, `hole`, `missing_yarn`, `stain`) plus defect-free fabric samples.
- **Leakage Prevention**: During TextileGuard AI's dataset audit, cross-split leakage of related source images was detected in the original Roboflow split. All TextileGuard AI training and evaluation splits are rebuilt at the source-image and perceptual-hash cluster level (80% train / 10% validation / 10% untouched held-out test) with zero cross-split cluster overlap.
- **External Validation Dataset**: DME Fabric (`20250129_Fabric_defects`, 97 classification-only images across 5 folders: `broken thread`, `damage`, `holes`, `non defective`, `Stain`). Because DME Fabric has no bounding boxes and uses a different taxonomy, it is **never merged** into detection training; it is reserved strictly as an independent external cross-domain validation benchmark.

## Known Operational Limitations
1. **Small-Object Sensitivity**: Tiny needle marks and narrow missing-yarn threads occupy less than 1% of the image area and are more frequently missed than larger holes or high-contrast stains.
2. **Domain Shift**: Camera distance, uneven factory lighting, patterned/printed textiles, and fabrics unseen in FabriD V5 can degrade detection recall or produce false alarms.
3. **Imaging Best Practices for Operators**:
   - Capture fabric flat and taut under uniform diffuse lighting without strong glare or shadows.
   - Maintain consistent camera-to-fabric working distance so individual yarns remain crisp.
   - Avoid motion blur and heavy JPEG compression artifacts.
4. **Classical vs. Deep Learning Trade-offs**:
   - Classical HOG + SVM provides an interpretable image-level baseline useful for binary/multiclass sanity checks but cannot localize defect bounding boxes and struggles with spatially tiny defects.
   - YOLO11 object detection provides real-time bounding-box localization across multiple simultaneous defects per image and exports cleanly to ONNX Runtime for fast CPU deployment.
