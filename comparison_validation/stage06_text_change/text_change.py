"""Experimental, review-only text correspondence and local visual evidence."""

import math
import re
import unicodedata

import cv2
import numpy as np

from floorplan_change.coordinates import transform_polygon
from comparison_validation.stage06_ocr.task05_3_probe import overlap_metrics


def comparison_text(raw):
    """Normalize typography without guessing the meaning of separators."""
    text = "".join(unicodedata.normalize("NFKC", raw).split())
    ambiguous = bool(re.search(r"\d[,.]\d", text))
    return text, ambiguous


def associate_repeated_views(observations):
    """Attach repeats to one fixed anchor, without transitive merging."""
    anchors = []
    for obs in sorted(observations, key=lambda x: (
            x["frame_role"], x["engine_id"], x["source_view"] != "FULL_ROI",
            x["observation_id"])):
        matches = []
        for index, anchor in enumerate(anchors):
            first = anchor["anchor"]
            if (first["frame_id"], first["coordinate_id"], first["engine_id"]) != (
                    obs["frame_id"], obs["coordinate_id"], obs["engine_id"]):
                continue
            iou, _ = overlap_metrics(first["native_bbox_xyxy_edge"], obs["native_bbox_xyxy_edge"])
            if iou >= .7:
                matches.append((iou, index))
        matches.sort(reverse=True)
        if matches and (len(matches) == 1 or matches[0][0] > matches[1][0] + .1):
            anchors[matches[0][1]]["source_observations"].append(obs)
        else:
            anchors.append({"anchor": obs, "source_observations": [obs]})
    return anchors


def project_observations(groups, transform, comparable_mask):
    result = []
    h, w = comparable_mask.shape
    for group in groups:
        obs = group["anchor"]
        polygon = np.asarray(obs["native_polygon"], dtype=float)
        if obs["frame_role"] == "REFERENCE":
            if (obs["frame_id"], obs["coordinate_id"]) != (
                    transform.source.frame_id, transform.source.coordinate_id):
                raise ValueError("Reference observation does not match transform source")
            polygon = transform_polygon(polygon, transform, source=transform.source,
                                        destination=transform.destination)
            transform_id = transform.transform_id
        elif obs["frame_role"] == "TARGET":
            if (obs["frame_id"], obs["coordinate_id"]) != (
                    transform.destination.frame_id, transform.destination.coordinate_id):
                raise ValueError("Target observation does not match transform destination")
            transform_id = None
        else:
            raise ValueError("Unexpected frame role")
        x1, y1 = polygon.min(axis=0)
        x2, y2 = polygon.max(axis=0)
        if x1 >= x2 or y1 >= y2:
            raise ValueError("Empty projected observation")
        left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
        right, bottom = min(w, math.ceil(x2)), min(h, math.ceil(y2))
        # A partial box is not a fully supported correspondence.
        fully_inside = (x1 >= 0 and y1 >= 0 and x2 <= w and y2 <= h
                        and left < right and top < bottom
                        and bool(np.all(comparable_mask[top:bottom, left:right])))
        result.append({
            "anchor_observation_id": obs["observation_id"],
            "frame_role": obs["frame_role"],
            "engine_id": obs["engine_id"],
            "comparison_polygon": polygon.tolist(),
            "comparison_bbox": [float(x1), float(y1), float(x2), float(y2)],
            "projection_transform_id": transform_id,
            "comparison_status": "COMPARABLE_REVIEW" if fully_inside else "NOT_COMPARABLE",
            "source_observations": group["source_observations"],
        })
    return result


def spatial_correspondence(groups):
    """Record pairwise overlaps and degree-based split/merge ambiguity."""
    ref = [g for g in groups if g["frame_role"] == "REFERENCE"]
    tgt = [g for g in groups if g["frame_role"] == "TARGET"]
    links = []
    degrees = {}
    for a in ref:
        if a["comparison_status"] == "NOT_COMPARABLE":
            continue
        for b in tgt:
            if b["comparison_status"] == "NOT_COMPARABLE":
                continue
            iou, containment = overlap_metrics(a["comparison_bbox"], b["comparison_bbox"])
            if iou < .15 and containment < .5:
                continue
            aid, bid = a["anchor_observation_id"], b["anchor_observation_id"]
            degrees[aid] = degrees.get(aid, 0) + 1
            degrees[bid] = degrees.get(bid, 0) + 1
            links.append({"reference_id": aid, "target_id": bid,
                          "bbox_iou": iou, "intersection_over_smaller": containment})
    for link in links:
        r, t = degrees[link["reference_id"]], degrees[link["target_id"]]
        link["status"] = ("ONE_TO_ONE" if r == 1 and t == 1 else
                          "ONE_TO_MANY" if r > 1 and t == 1 else
                          "MANY_TO_ONE" if r == 1 and t > 1 else "AMBIGUOUS")
    statuses = []
    for group in groups:
        oid = group["anchor_observation_id"]
        status = group["comparison_status"]
        if status != "NOT_COMPARABLE":
            status = "LINKED" if oid in degrees else "UNMATCHED_" + group["frame_role"]
        statuses.append({"observation_id": oid, "status": status})
    return links, statuses


def text_relation(reference, target):
    left, a = comparison_text(reference)
    right, b = comparison_text(target)
    if not left or not right:
        return "RECOGNITION_UNAVAILABLE"
    if left == right:
        return "SAME_OBSERVED_TEXT"
    if a or b:
        return "AMBIGUOUS_SEPARATOR_REVIEW"
    if left in right or right in left:
        return "PARTIAL_OR_CHANGED_REVIEW"
    numeric = lambda s: bool(re.fullmatch(r"[+-]?\d+", s))
    return "NUMERIC_CHANGED_REVIEW" if numeric(left) and numeric(right) else "TEXT_CHANGED_REVIEW"


def observation_coverage(groups, shape, comparable):
    if comparable.shape != shape:
        raise ValueError("Coverage dimensions must agree")
    coverage = np.zeros(shape, np.uint8)
    for group in groups:
        if group["comparison_status"] == "NOT_COMPARABLE":
            continue
        polygon = np.rint(np.asarray(group["comparison_polygon"]) - .5).astype(np.int32)
        cv2.fillPoly(coverage, [polygon], 1)
    return coverage.astype(bool) & comparable.astype(bool)


def local_visual_masks(reference, target, coverage):
    """Independent pixel, binary and boundary hypotheses; no local alignment."""
    if reference.shape != target.shape or coverage.shape != target.shape[:2]:
        raise ValueError("Image and coverage dimensions must agree")
    rg = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    ink_r, ink_t = rg < 210, tg < 210
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Intensity residuals tolerate one pixel of displacement and 20 intensity levels.
    r_min = cv2.erode(rg, kernel).astype(np.int16)
    t_min = cv2.erode(tg, kernel).astype(np.int16)
    pixel_added = (tg.astype(np.int16) + 20 < r_min) & ink_t & coverage
    pixel_removed = (rg.astype(np.int16) + 20 < t_min) & ink_r & coverage
    binary_added = ink_t & ~ink_r & coverage
    binary_removed = ink_r & ~ink_t & coverage
    boundary_r = ink_r & ~cv2.erode(ink_r.astype(np.uint8), kernel).astype(bool)
    boundary_t = ink_t & ~cv2.erode(ink_t.astype(np.uint8), kernel).astype(bool)
    near_r = cv2.dilate(boundary_r.astype(np.uint8), kernel).astype(bool)
    near_t = cv2.dilate(boundary_t.astype(np.uint8), kernel).astype(bool)
    contour_added = boundary_t & ~near_r & coverage
    contour_removed = boundary_r & ~near_t & coverage
    return {"T2_A": (pixel_added, pixel_removed),
            "T2_B": (binary_added, binary_removed),
            "T2_C": (contour_added, contour_removed)}
