"""Conservative visual-difference classification before structural evaluation."""
import cv2
import numpy as np


CATEGORIES = ("STRUCTURAL_CANDIDATE", "NON_STRUCTURAL", "REVIEW")


def _features(region, added, removed):
    x1, y1, x2, y2 = region["bbox"]
    evidence = (added | removed)[y1:y2, x1:x2]
    height, width = evidence.shape
    changed = int(np.count_nonzero(evidence))
    area = max(height * width, 1)
    major, minor = max(width, height), max(1, min(width, height))
    projection = evidence.sum(axis=0 if width >= height else 1)
    occupied = projection > 0
    axis_coverage = float(np.count_nonzero(occupied) / max(len(projection), 1))
    component_count = int(cv2.connectedComponentsWithStats(np.uint8(evidence), 8)[0] - 1)
    return {"bbox_width": width, "bbox_height": height, "changed_pixels": changed,
            "fill_ratio": float(changed / area), "aspect_ratio": float(major / minor),
            "minor_major_ratio": float(minor / major), "axis_coverage": axis_coverage,
            "evidence_component_count": component_count}


def classify_change_regions(regions, added, removed):
    structural, non_structural, review = [], [], []
    for region in regions:
        features = _features(region, added, removed)
        line_like = (features["minor_major_ratio"] <= .08 and
                     features["axis_coverage"] >= .55)
        sparse = features["fill_ratio"] <= .08
        fragmented = (features["axis_coverage"] < .45 or
                      features["evidence_component_count"] >= 4)
        if sparse or line_like:
            category, reason = "NON_STRUCTURAL", "sparse_or_line_like"
        elif fragmented or features["fill_ratio"] < .25:
            category, reason = "REVIEW", "ambiguous_region_geometry"
        else:
            category, reason = "STRUCTURAL_CANDIDATE", "filled_region_support"
        item = {**region, "classification": category, "classification_reason": reason,
                "non_structural_features": features}
        if category == "STRUCTURAL_CANDIDATE":
            structural.append(item)
        elif category == "NON_STRUCTURAL":
            non_structural.append(item)
        else:
            review.append(item)
    return structural, non_structural, review


def category_masks(regions, added, removed):
    masks = {}
    for category in CATEGORIES:
        selected = np.zeros_like(added, bool)
        for region in regions:
            if region.get("classification") != category:
                continue
            x1, y1, x2, y2 = region["bbox"]
            selected[y1:y2, x1:x2] |= (added | removed)[y1:y2, x1:x2]
        masks[category] = selected
    return masks
