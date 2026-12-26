# TextileGuard AI — Fabric Defect Taxonomy & Visual Inspection Guide

## Overview
This knowledge base document describes the four fabric defect categories supported by the TextileGuard AI vision model trained on the FabriD V5 dataset (CC BY 4.0). It is an educational and operational guide for quality inspectors using TextileGuard AI and does not replace formal customer-specific acceptance agreements.

## 1. Needle Mark (`needle_mark`)
- **Visual appearance**: Small, often repeated pinholes, vertical/horizontal stitch-line indentations, or tight clusters of micro-punctures running along a wale or course direction.
- **Common manufacturing causes**: Blunt, bent, or damaged knitting/sewing needles; incorrect needle gauge for fabric weight; excessive needle penetration force; improper presser-foot tension.
- **Inspection characteristics**: Needle marks are typically the smallest bounding-box defects in FabriD V5 and frequently occur in closely spaced clusters. Because of their small spatial footprint at 640px input resolution, single-pass detectors have lower recall on faint or micro-scale needle marks. Human visual verification under raking light is recommended when needle marks are suspected.
- **Corrective actions on the production floor**: Inspect and replace worn needles, verify needle-to-yarn compatibility, check tension springs, and isolate the affected fabric roll segment for secondary review.

## 2. Hole (`hole`)
- **Visual appearance**: Localized complete perforation or rupture through the fabric structure where background light or contrasting surface shows through, often surrounded by frayed or broken yarn ends.
- **Common manufacturing causes**: Mechanical snagging on loom/knitting parts, excessive yarn tension causing burst loops, cutting or sharp-edge abrasion during handling, chemical weakening, or severe needle damage.
- **Inspection characteristics**: Holes present high visual contrast and clear structural disruption, making them one of the more reliably detected classes by object detection models. Even a single confirmed hole generally affects structural integrity and garment usability.
- **Corrective actions on the production floor**: Flag roll location immediately, inspect guide rollers and take-down mechanisms for burrs or sharp edges, and evaluate whether the segment must be cut out or rejected.

## 3. Missing Yarn (`missing_yarn`)
- **Visual appearance**: Elongated linear gaps, thin streaks, or ladder-like voids running along the warp or weft direction (or dropped wales/courses in knits) where an expected thread is absent or broken.
- **Common manufacturing causes**: Broken warp or weft yarn not caught by stop-motion sensors, empty bobbin or creel feed interruption, knot slippage, or improper thread-up.
- **Inspection characteristics**: Missing yarn defects often have extreme aspect ratios (very long and narrow) and low local contrast against textured or patterned weaves, making bounding-box localization challenging. Models may split a single long missing-yarn line into multiple short detections or miss low-contrast lines.
- **Corrective actions on the production floor**: Check warp/weft stop-motion sensors, inspect yarn cones and tensioners, verify yarn tensile quality, and review the full width of the fabric roll for continuation of the linear defect.

## 4. Stain (`stain`)
- **Visual appearance**: Irregular discolored patches, spots, oil smears, dye blotches, or water-ring marks that alter local color or luminance without necessarily breaking the yarn structure.
- **Common manufacturing causes**: Machine lubricant or oil drips from loom/knitting heads, stray dye or finishing chemical splashes, dirty handling rollers, improper storage, or condensation marks.
- **Inspection characteristics**: Stains vary widely in size, shape, and edge sharpness. Dark oil stains on light fabrics yield high model confidence, whereas faint or color-matched stains on dark/patterned fabrics can reduce sensitivity.
- **Corrective actions on the production floor**: Check overhead lubrication points and drip trays, verify clean handling procedures, and evaluate whether spot-cleaning or re-scouring can salvage the fabric before rejection.
