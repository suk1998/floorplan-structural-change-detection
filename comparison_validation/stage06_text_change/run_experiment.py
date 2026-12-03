"""Generate preliminary Task 06 evidence before any GT review."""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import (
    DIAGNOSTICS_PATH, REFERENCE_PATH, TARGET_PATH,
)
from comparison_validation.stage06_text_change.text_change import (
    associate_repeated_views, local_visual_masks, project_observations,
    observation_coverage, spatial_correspondence, text_relation,
)
from floorplan_change.config import Config
from floorplan_change.coordinates import (
    opencv_center_to_edge_transform, transform_mask, transform_polygon,
)
from floorplan_change.difference import difference_masks
from floorplan_change.pipeline import run_pipeline
from floorplan_change.ui.pdf_loader import load_frame

HERE = Path(__file__).resolve().parent
PRIOR = ROOT / "comparison_validation" / "stage06_ocr" / "task05-3"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def mask_hash(mask):
    return sha(np.ascontiguousarray(mask).tobytes())


def validate_inputs():
    diagnostics = read(DIAGNOSTICS_PATH)
    frozen = diagnostics["inputs"]
    prior = read(PRIOR / "multi_ocr_detection_union.json")
    for path, key in ((REFERENCE_PATH, "reference_pdf_sha256"),
                      (TARGET_PATH, "target_pdf_sha256")):
        actual = sha(path.read_bytes())
        if actual != frozen[key] or actual != prior["fixed_inputs"][key]:
            raise RuntimeError(f"PDF identity mismatch: {key}")
    reference = load_frame(REFERENCE_PATH, "REFERENCE", page=4, zoom=2.)
    target = load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.)
    for frame, key in ((reference, "reference_render_sha256"),
                       (target, "target_render_sha256")):
        actual = mask_hash(frame.image)
        if actual != frozen[key] or actual != prior["fixed_inputs"][key]:
            raise RuntimeError(f"Render identity mismatch: {key}")
    cfg = Config(**frozen["config"])
    result = run_pipeline(reference, target, config=cfg)
    alignment = result["alignment_result"]
    if alignment.status == "FAILED" or alignment.validation_status != "VERIFIED":
        raise RuntimeError("Alignment is not independently verified")
    counts = {
        "change_regions": len(result["changes"]),
        "raw_changed_pixels": result["manifest"]["raw_changed_pixels"],
        "retained_changed_pixels": int(np.count_nonzero(result["added_mask"] | result["removed_mask"])),
        "suppressed_regions": len(result["rejected_candidates"]),
    }
    if counts != prior["raster_baseline_verified"]:
        raise RuntimeError(f"Raster baseline mismatch: {counts}")
    if alignment.target_to_reference.transform_id != prior["alignment_transform_id"]:
        raise RuntimeError("Alignment transform identity mismatch")
    saved_center = diagnostics["same_process_runs"][0]["ecc"]["selected_final_matrix_center"]
    saved_edge = opencv_center_to_edge_transform(saved_center)
    if not np.allclose(alignment.reference_to_target.matrix, saved_edge, rtol=0, atol=1e-12):
        raise RuntimeError("Alignment matrix differs from the frozen baseline")
    if not np.allclose(alignment.target_to_reference.matrix, np.linalg.inv(saved_edge),
                       rtol=0, atol=1e-12):
        raise RuntimeError("Inverse alignment matrix differs from the frozen baseline")
    roi_t = np.asarray(result["subject_roi_mask"], dtype=bool)
    roi_r = transform_mask(roi_t, alignment.target_to_reference,
                           source=target.native_coordinate,
                           destination=reference.native_coordinate)
    for role, mask in (("REFERENCE", roi_r), ("TARGET", roi_t)):
        if mask_hash(mask) != prior["roi_mask_sha256"][role]:
            raise RuntimeError(f"ROI identity mismatch: {role}")
    return reference, target, result, cfg, prior, counts


def bbox_for_polygon(polygon, shape):
    points = np.asarray(polygon)
    h, w = shape[:2]
    return [max(0, math.floor(points[:, 0].min())),
            max(0, math.floor(points[:, 1].min())),
            min(w, math.ceil(points[:, 0].max())),
            min(h, math.ceil(points[:, 1].max()))]


def rect_union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def draw_box(image, box, color):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 1, cv2.LINE_AA)


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def draw_candidates(frame, candidates, alignment, path, title):
    canvas = frame.image.copy()
    for item in candidates:
        x1, y1, x2, y2 = item["comparison_bbox"]
        polygon = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
        if frame.role == "REFERENCE":
            polygon = transform_polygon(polygon, alignment.target_to_reference)
        points = np.rint(polygon - .5).astype(np.int32)
        cv2.polylines(canvas, [points], True,
                      (255, 0, 0) if frame.role == "REFERENCE" else (0, 0, 255),
                      1, cv2.LINE_AA)
    cv2.rectangle(canvas, (10, 10), (1000, 42), (255, 255, 255), -1)
    cv2.putText(canvas, title, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    save(path, canvas)


def main():
    started = time.perf_counter()
    ref, target, raster, cfg, prior, counts = validate_inputs()
    alignment = raster["alignment_result"]
    observations = prior["original_observations"]
    if len({o["observation_id"] for o in observations}) != len(observations):
        raise ValueError("Duplicate observation identifiers")
    groups = project_observations(associate_repeated_views(observations),
                                  alignment.reference_to_target, alignment.comparable_mask)
    links, statuses = spatial_correspondence(groups)
    by_id = {g["anchor_observation_id"]: g for g in groups}
    cross = read(PRIOR / "cross_recognition_evidence.json")["results"]
    cross += read(PRIOR / "cross_korean_recognition.json")["results"]
    glm = read(PRIOR / "glm_complementary_evidence.json")["records"]
    support = {}
    for item in cross:
        support.setdefault(item["source_observation_id"], []).append(item)

    candidates = []
    for link in links:
        r, t = by_id[link["reference_id"]], by_id[link["target_id"]]
        ra, ta = r["source_observations"][0], t["source_observations"][0]
        relation = text_relation(ra["raw_text"], ta["raw_text"])
        if relation in ("SAME_OBSERVED_TEXT", "RECOGNITION_UNAVAILABLE"):
            continue
        ids = [o["observation_id"] for g in (r, t) for o in g["source_observations"]]
        candidates.append({
            "candidate_id": f"T1-{len(candidates)+1:05d}", "status": "REVIEW",
            "text_relation": relation, "correspondence": link,
            "reference_raw_text": ra["raw_text"], "target_raw_text": ta["raw_text"],
            "source_observation_ids": ids,
            "cross_recognition": [record for oid in ids for record in support.get(oid, [])],
            "glm_crop_level_records": [
                item for item in glm if set(ids) & set(item["overlapping_detector_observation_ids"])
            ],
            "comparison_bbox": rect_union(r["comparison_bbox"], t["comparison_bbox"]),
        })
    for status in statuses:
        if status["status"] not in ("UNMATCHED_REFERENCE", "UNMATCHED_TARGET"):
            continue
        group = by_id[status["observation_id"]]
        candidates.append({
            "candidate_id": f"T1-{len(candidates)+1:05d}", "status": "REVIEW",
            "text_relation": status["status"] + "_NOT_CONFIRMED_ADDITION_OR_DELETION",
            "opposite_side_reobservation": "NOT_YET_RUN",
            "source_observation_ids": [o["observation_id"] for o in group["source_observations"]],
            "comparison_bbox": group["comparison_bbox"],
        })
    coverage = observation_coverage(groups, target.image.shape[:2], alignment.comparable_mask)
    methods = local_visual_masks(alignment.aligned_reference, target.image, coverage)
    visual = []
    for group in groups:
        if group["comparison_status"] == "NOT_COMPARABLE":
            continue
        x1, y1, x2, y2 = bbox_for_polygon(group["comparison_polygon"], coverage.shape)
        roi = np.zeros((y2-y1, x2-x1), np.uint8)
        points = np.rint(np.asarray(group["comparison_polygon"]) - [x1+.5, y1+.5]).astype(np.int32)
        cv2.fillPoly(roi, [points], 1)
        roi = roi.astype(bool)
        metrics = {}
        for name, (added, removed) in methods.items():
            metrics[name] = {"added_pixels": int(np.count_nonzero(added[y1:y2, x1:x2] & roi)),
                             "removed_pixels": int(np.count_nonzero(removed[y1:y2, x1:x2] & roi))}
        if any(m["added_pixels"] or m["removed_pixels"] for m in metrics.values()):
            visual.append({"candidate_id": f"T2-{len(visual)+1:05d}",
                           "status": "REVIEW_NOT_CONFIRMED_CHANGE",
                           "source_observation_ids": [o["observation_id"] for o in group["source_observations"]],
                           "comparison_bbox": group["comparison_bbox"], "methods": metrics})
    raw_added, raw_removed = difference_masks(
        alignment.aligned_reference, target.image, alignment.comparable_mask, cfg)
    raw = raw_added | raw_removed
    kept = (raster["added_mask"] | raster["removed_mask"]) > 0
    t2_mask = np.logical_or.reduce([a | b for a, b in methods.values()])
    correspondence = {
        "status": "PRELIMINARY_NOT_EVENT_MATCHING", "reference_to_target": {
            "transform_id": alignment.reference_to_target.transform_id,
            "matrix_pixel_edge": alignment.reference_to_target.matrix.tolist()},
        "target_to_reference": {"transform_id": alignment.target_to_reference.transform_id,
                                "matrix_pixel_edge": alignment.target_to_reference.matrix.tolist()},
        "baseline_actual": counts, "groups": groups, "links": links, "statuses": statuses,
        "method": "same-engine fixed-anchor IoU >= .7; cross-frame bbox IoU >= .15 or containment >= .5",
        "limitations": "Pairwise bbox overlap, not confirmed object identity; no transitive merge. "
                       "Comparable mask is a conservative raster-derived restriction, not OCR coverage.",
    }
    write(HERE / "text_correspondence_evidence.json", correspondence)
    write(HERE / "t1_ocr_change_evidence.json", {
        "status": "PRELIMINARY", "candidates": candidates,
        "limitation": "All candidates require review; unmatched re-observation is not yet performed."})
    write(HERE / "t2_local_visual_evidence.json", {
        "status": "PRELIMINARY", "candidates": visual,
        "parameters": {"ink_threshold": 210, "pixel_intensity_margin": 20,
                       "pixel_and_boundary_neighborhood_px": 1, "local_alignment": "NOT_APPLIED"},
        "coverage": "union of comparable detector polygons; both-detectors-missed areas unknown",
        "limitations": "Binary XOR and local contours include rendering and alignment differences."})
    write(HERE / "text_change_union_evidence.json", {
        "status": "PRELIMINARY_NOT_DEDUPLICATED", "t1": candidates, "t2": visual,
        "limitations": "No event identity established; original candidate evidence preserved separately."})
    write(HERE / "raster_suppression_review.json", {
        "status": "PRELIMINARY_NOT_VISUALLY_REVIEWED", "baseline_actual": counts,
        "t2_union_pixels": int(t2_mask.sum()), "raster_raw_overlap_pixels": int((t2_mask & raw).sum()),
        "raster_retained_overlap_pixels": int((t2_mask & kept).sum()),
        "raw_but_not_retained_overlap_pixels": int((t2_mask & raw & ~kept).sum()),
        "suppressed_regions": raster["rejected_candidates"],
        "limitations": "Pixel overlap does not establish a true suppressed text change or its cause."})
    for frame in (ref, target):
        role = frame.role.lower()
        draw_candidates(frame, candidates, alignment, HERE / f"{role}_t1_text_changes.png",
                        f"{frame.role} OCR hypotheses - REVIEW")
        draw_candidates(frame, visual, alignment, HERE / f"{role}_t2_visual_changes.png",
                        f"{frame.role} local visual hypotheses - REVIEW")
        draw_candidates(frame, candidates + visual, alignment,
                        HERE / f"{role}_text_change_union.png",
                        f"{frame.role} text path hypotheses - REVIEW")
    write(HERE / "execution_cost_report.json", {
        "runtime_seconds": time.perf_counter() - started, "new_ocr_inference_calls": 0,
        "new_gpu_inference_calls": 0, "source_ocr_costs": str(PRIOR / "execution_cost_report.json"),
        "status": "PRELIMINARY"})
    print(json.dumps({"baseline": counts, "anchors": len(groups), "links": len(links),
                      "t1_candidates": len(candidates), "t2_candidates": len(visual),
                      "seconds": time.perf_counter()-started}, ensure_ascii=False))


if __name__ == "__main__":
    main()
