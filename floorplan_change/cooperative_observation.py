"""Bounded observation and context analysis for Stage 08 experiments."""

import math
import re
from collections import defaultdict

import cv2
import numpy as np

from comparison_validation.stage06_ocr.task05_3_symbol import projection_components


def pattern_features(text, image):
    """Characterize suspicious OCR without deleting the original reading."""
    repeated = bool(re.search(r"([.\u00b7\u2022_\-])(?:\s*\1){3,}", text))
    data = projection_components(image)
    components = data["components_xywh_area"]
    small = [c for c in components if c[2] <= 8 and c[3] <= 8 and c[4] <= 48]
    centers = sorted((c[0] + c[2] / 2, c[1] + c[3] / 2) for c in small)
    cadence = None
    axis = None
    straightness = None
    if len(centers) >= 4:
        points = np.asarray(centers, dtype=float)
        axis = int(np.argmax(np.ptp(points, axis=0)))
        points = points[np.argsort(points[:, axis])]
        gaps = np.diff(points[:, axis])
        straightness = float(np.std(points[:, 1-axis]))
        if gaps.size and gaps.mean() > 0:
            cadence = float(gaps.std() / gaps.mean())
    horizontal = max((c[2] / max(1, c[3]) for c in components), default=0.0)
    vertical = max((c[3] / max(1, c[2]) for c in components), default=0.0)
    regular = cadence is not None and cadence <= .35 and straightness <= 2.0
    letters_or_numbers = bool(re.search(r"[^\W_]", text, flags=re.UNICODE))
    if repeated and regular and not letters_or_numbers:
        category = "GEOMETRIC_PATTERN_CANDIDATE"
    elif repeated and letters_or_numbers:
        category = "MIXED_PATTERN"
    elif repeated:
        category = "UNKNOWN"
    else:
        category = "TEXT_CANDIDATE"
    return {"category": category, "repeated_punctuation": repeated,
            "component_count": len(components), "small_component_count": len(small),
            "components_xywh_area": components, "small_centers_xy": centers,
            "major_axis": axis, "center_line_std_pixels": straightness,
            "gap_coefficient_of_variation": cadence,
            "maximum_horizontal_aspect": horizontal, "maximum_vertical_aspect": vertical,
            "horizontal_projection": data["horizontal_projection"],
            "vertical_projection": data["vertical_projection"],
            "classification_status": "HYPOTHESIS_NOT_VERIFIED",
            "physical_evidence_preserved": True}


def bounds(box, width, height, margin=0):
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError("A finite xyxy box is required.")
    x1, y1, x2, y2 = box
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Box must have nonzero area.")
    return [max(0, math.floor(x1-margin)), max(0, math.floor(y1-margin)),
            min(width, math.ceil(x2+margin)), min(height, math.ceil(y2+margin))]


def spatial_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def review_diagnosis(comparisons, before, after, detector_polygon_count, physical):
    """Classify a review reason, not the truth of a change."""
    relations = {row["relation"] for row in comparisons}
    agreements = {row["role"] for row in comparisons if row["relation"] == "AGREES"}
    if "CONFLICTS" in relations:
        return "OCR_CONFLICT_REVIEW"
    if len(agreements) == 2 and before is not None and after is not None and before != after:
        return "TEXT_DIFFERENCE_SUPPORT_REVIEW"
    if detector_polygon_count:
        return "NEW_DETECTION_REVIEW"
    if "NO_ORIGINAL" in relations:
        return "NEW_READING_REVIEW"
    if physical["status"] == "COMPLETED" and any(
            value["added"] or value["removed"] for value in physical["counts"].values()):
        return "PHYSICAL_RESIDUAL_REVIEW"
    return "INSUFFICIENT_EVIDENCE_REVIEW"


def expand_intersecting_components(image, box, coverage, *, margin=8):
    """Propose an extent from components crossing the seed; never call it a detection."""
    h, w = image.shape[:2]
    if coverage.shape != (h, w):
        raise ValueError("Coverage does not match image.")
    x1, y1, x2, y2 = bounds(box, w, h, margin)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Component search is outside the frame.")
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    ink = ((gray < 210) & coverage[y1:y2, x1:x2]).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    result = list(box)
    used = []
    for i in range(1, count):
        x, y, cw, ch, area = (int(v) for v in stats[i, :5])
        candidate = [x+x1, y+y1, x+x1+cw, y+y1+ch]
        if (area > 0 and cw < x2-x1 and ch < y2-y1 and
                spatial_overlap(candidate, box)):
            result = [min(result[0], candidate[0]), min(result[1], candidate[1]),
                      max(result[2], candidate[2]), max(result[3], candidate[3])]
            used.append(candidate)
    return {"bbox_native": result, "seed_bbox_native": list(box),
            "component_boxes_native": used, "search_margin_pixels": margin,
            "status": "OBJECT_EXTENT_HYPOTHESIS_NOT_DETECTION"}


def context_measurement(reference_aligned, target, mask, object_box, *, margin=24):
    """Measure surrounding image agreement without moving either image."""
    if reference_aligned.shape != target.shape or mask.shape != target.shape[:2]:
        raise ValueError("Images and comparable mask must share a frame.")
    h, w = mask.shape
    outer = bounds(object_box, w, h, margin)
    x1, y1, x2, y2 = outer
    inside = bounds(object_box, w, h, 2)
    valid = mask[y1:y2, x1:x2].copy()
    context_region = np.ones_like(valid, dtype=bool)
    a, b, c, d = inside
    valid[max(0, b-y1):min(y2-y1, d-y1), max(0, a-x1):min(x2-x1, c-x1)] = False
    context_region[max(0, b-y1):min(y2-y1, d-y1), max(0, a-x1):min(x2-x1, c-x1)] = False
    gray_ref = cv2.cvtColor(reference_aligned[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    gray_tgt = cv2.cvtColor(target[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    ink_ref = (gray_ref < 210) & valid
    ink_tgt = (gray_tgt < 210) & valid
    near_r = cv2.dilate(ink_ref.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near_t = cv2.dilate(ink_tgt.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    count_r, count_t = int(ink_ref.sum()), int(ink_tgt.sum())
    supported = int((ink_ref & near_t).sum() + (ink_tgt & near_r).sum())
    agreement = supported / (count_r + count_t) if count_r + count_t else None
    return {"context_bbox_comparison": outer, "excluded_object_bbox_comparison": inside,
            "comparable_pixels": int(valid.sum()), "reference_ink_pixels": count_r,
            "target_ink_pixels": count_t, "symmetric_1px_ink_agreement": agreement,
            "context_coverage_fraction": float(valid.sum() / context_region.sum()) if context_region.any() else 0,
            "status": "OBSERVED" if valid.any() else "NOT_COMPARABLE",
            "context_is_not_independent_of_global_alignment": True,
            "local_alignment_applied": False}


def diagnose_requests(items, ocr_items, *, per_category=3):
    """Use evidence categories and spatial hints only to choose observation requests."""
    if not isinstance(per_category, int) or isinstance(per_category, bool) or per_category < 0:
        raise ValueError("per_category must be nonnegative")
    groups = defaultdict(list)
    boxes = [o["comparison_geometry"]["bbox"] for o in ocr_items
             if o["comparison_geometry"]["status"] != "UNAVAILABLE"]
    for item in items:
        geo = item["comparison_geometry"]
        if geo["status"] == "UNAVAILABLE":
            continue
        algorithm = item["source_algorithm"]
        text_relation = str(item["observations"].get("text_relation", ""))
        if algorithm == "T1" and text_relation.startswith("UNMATCHED_"):
            kind = "ONE_SIDE_MISSING"
        elif algorithm == "T1" and "correspondence" in item["observations"]:
            kind = "RECOGNITION_CONFLICT"
        elif algorithm == "R_SUPPRESSED" and not any(spatial_overlap(geo["bbox"], b) for b in boxes):
            kind = "BOTH_OCR_UNOBSERVED_SMALL_RASTER"
        else:
            continue
        groups[kind].append(item)
    selected, skipped = [], []
    for kind in sorted(groups):
        for i, item in enumerate(sorted(groups[kind], key=lambda x: x["evidence_id"])):
            row = {"source_evidence_id": item["evidence_id"], "reason": kind,
                   "comparison_bbox": item["comparison_geometry"]["bbox"]}
            if i < per_category:
                selected.append(row)
            else:
                skipped.append({**row, "status": "NOT_PROCESSED_BUDGET"})
    return selected, skipped


def correspondence(item, context):
    """Use unchanged surrounding pixels as supporting, not conclusive, evidence."""
    obs = item["observations"]
    link = obs.get("correspondence")
    if item["comparison_geometry"]["status"] == "UNAVAILABLE" or context["status"] == "NOT_COMPARABLE":
        return {"status": "NOT_COMPARABLE", "reason_codes": ["INSUFFICIENT_COMPARABLE_CONTEXT"]}
    if link is None:
        return {"status": "UNMATCHED", "reason_codes": ["NO_OPPOSITE_OBSERVATION"]}
    sufficient = (context["context_coverage_fraction"] >= .95 and
                  context["reference_ink_pixels"] >= 40 and context["target_ink_pixels"] >= 40 and
                  context["symmetric_1px_ink_agreement"] is not None and
                  context["symmetric_1px_ink_agreement"] >= .95)
    if sufficient and link["status"] == "ONE_TO_ONE":
        status = "SAME_ENTITY_SUPPORTED"
        reasons = ["ONE_TO_ONE_SPATIAL_CANDIDATE", "SURROUNDING_INK_AGREEMENT"]
    else:
        status = "AMBIGUOUS"
        reasons = ["COMPETING_OR_WEAK_CONTEXT", "SPATIAL_OVERLAP_NOT_SUFFICIENT"]
    return {"status": status, "reason_codes": reasons, "candidate": link,
            "context": context, "thresholds": {"minimum_ink_per_side": 40,
                                               "minimum_context_coverage_fraction": .95,
                                               "minimum_symmetric_agreement": .95},
            "attribute_equality_not_required": True}
