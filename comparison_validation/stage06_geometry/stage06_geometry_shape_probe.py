"""Compare direct shape measurements with the preserved Raster/LSD/G0 baselines."""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "shape_comparison"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import stage06_geometry_probe as task04
from floorplan_change.config import Config
from floorplan_change.pipeline import run_pipeline
from floorplan_change.region_geometry import (
    GeometrySettings,
    compare_geometry_shapes,
    run_geometry_comparison,
)
from floorplan_change.ui.pdf_loader import load_frame
from floorplan_change.coordinates import transform_points


GT_IMAGE_PATH = ROOT / "GT" / "84A_Ground_Truth.png"
GT_TARGET_PANEL_LEFT = 1000
SHAPE_COLORS = {
    "raster": (0, 0, 255),
    "lsd": (255, 0, 255),
    "geometry_region": (255, 220, 0),
    "geometry_shape": (0, 165, 255),
    "gt_marker": (255, 255, 0),
}
ATTRIBUTE_COLORS = {
    "area": (0, 0, 255),
    "perimeter": (255, 0, 255),
    "centroid": (0, 255, 255),
    "contour": (0, 165, 255),
    "boundary": (255, 180, 0),
    "topology": (0, 220, 0),
}


def _save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def _mask_overlay(image, mask, color):
    overlay = image.copy()
    if np.any(mask):
        tint = np.empty_like(overlay)
        tint[:] = color
        overlay[mask] = cv2.addWeighted(
            image[mask], .35, tint[mask], .65, 0.)
    return overlay


def _comparison_overlay(image, left, right, left_color, right_color):
    partition = task04._pair_partition(left, right)
    colors = np.zeros_like(image)
    colors[partition["left_only"]] = left_color
    colors[partition["right_only"]] = right_color
    colors[partition["common"]] = (0, 220, 0)
    return cv2.addWeighted(image, .55, colors, .9, 0.)


def _path_color(name):
    return {
        "R": SHAPE_COLORS["raster"],
        "L": SHAPE_COLORS["lsd"],
        "G0": SHAPE_COLORS["geometry_region"],
        "G1": SHAPE_COLORS["geometry_shape"],
    }[name]


def _draw_observations(image, observations, path):
    task04._draw_region_observations(image, observations, path)


def _gt_visual_registration(gt_image, target_image):
    if GT_TARGET_PANEL_LEFT >= gt_image.shape[1]:
        raise ValueError("GT target panel crop is outside the composite image.")
    panel = gt_image[:, GT_TARGET_PANEL_LEFT:]
    panel_gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target_image, cv2.COLOR_BGR2GRAY)
    detector = cv2.SIFT_create(
        nfeatures=12000, contrastThreshold=.015, edgeThreshold=12)
    panel_keypoints, panel_descriptors = detector.detectAndCompute(
        panel_gray, None)
    target_keypoints, target_descriptors = detector.detectAndCompute(
        target_gray, None)
    if panel_descriptors is None or target_descriptors is None:
        raise RuntimeError("Could not extract features for GT visual alignment.")
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        panel_descriptors, target_descriptors, k=2)
    good = [first for first, second in matches
            if first.distance < .72 * second.distance]
    if len(good) < 30:
        raise RuntimeError(
            f"Too few GT visual alignment matches: {len(good)}")
    source_points = np.float32([
        panel_keypoints[item.queryIdx].pt for item in good
    ]).reshape(-1, 1, 2)
    target_points = np.float32([
        target_keypoints[item.trainIdx].pt for item in good
    ]).reshape(-1, 1, 2)
    cv2.setRNGSeed(20261127)
    transform, inlier_mask = cv2.findHomography(
        source_points, target_points, cv2.RANSAC, 3.0)
    if transform is None or inlier_mask is None:
        raise RuntimeError("GT visual alignment did not produce a transform.")
    inliers = inlier_mask.ravel().astype(bool)
    projected = cv2.perspectiveTransform(source_points, transform).reshape(-1, 2)
    residuals = np.linalg.norm(
        projected - target_points.reshape(-1, 2), axis=1)[inliers]
    if int(inliers.sum()) < 30 or not np.isfinite(residuals).all():
        raise RuntimeError("GT visual alignment failed its diagnostic check.")

    red = (
        (panel[:, :, 2] > 120) &
        (panel[:, :, 2] > panel[:, :, 1] * 1.4) &
        (panel[:, :, 2] > panel[:, :, 0] * 1.4)
    )
    mapped_markers = cv2.warpPerspective(
        np.uint8(red), transform,
        (target_image.shape[1], target_image.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    contours, _ = cv2.findContours(
        np.uint8(mapped_markers), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return mapped_markers, contours, {
        "status": "VISUALIZATION_ONLY",
        "target_panel_crop_left_px": GT_TARGET_PANEL_LEFT,
        "feature_match_count": len(good),
        "ransac_inlier_count": int(inliers.sum()),
        "ransac_inlier_ratio": float(inliers.mean()),
        "median_reprojection_error_px": float(np.median(residuals)),
        "p95_reprojection_error_px": float(np.percentile(residuals, 95)),
        "method": "SIFT ratio matches + homography RANSAC; no event scoring",
        "homography_saved": False,
        "event_boxes_extracted": False,
    }


def _save_exclusive_crops(reference, target, mask, inverse_transform, out_dir,
                          limit=12):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(mask), connectivity=8)
    regions = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area:
            regions.append((area, y, x, width, height, label))
    regions.sort(key=lambda item: (-item[0], item[1], item[2]))
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for rank, (area, y, x, width, height, label) in enumerate(regions[:limit], 1):
        x1, y1 = max(0, x - 32), max(0, y - 32)
        x2 = min(target.shape[1], x + width + 32)
        y2 = min(target.shape[0], y + height + 32)
        target_crop = target[y1:y2, x1:x2].copy()
        target_crop[labels[y1:y2, x1:x2] == label] = SHAPE_COLORS["geometry_shape"]
        target_box = np.asarray([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2],
        ], dtype=np.float64)
        reference_box = transform_points(
            target_box, inverse_transform,
            source=inverse_transform.source,
            destination=inverse_transform.destination)
        rx1 = max(0, int(np.floor(reference_box[:, 0].min())) - 2)
        ry1 = max(0, int(np.floor(reference_box[:, 1].min())) - 2)
        rx2 = min(reference.shape[1], int(np.ceil(reference_box[:, 0].max())) + 2)
        ry2 = min(reference.shape[0], int(np.ceil(reference_box[:, 1].max())) + 2)
        reference_crop = reference[ry1:ry2, rx1:rx2].copy()
        height_out = max(reference_crop.shape[0], target_crop.shape[0])

        def resize_to_height(crop):
            width_out = max(1, round(crop.shape[1] * height_out / crop.shape[0]))
            return cv2.resize(
                crop, (width_out, height_out), interpolation=cv2.INTER_AREA)

        left, right = resize_to_height(reference_crop), resize_to_height(target_crop)
        header = np.full((28, left.shape[1] + right.shape[1], 3), 255, np.uint8)
        cv2.putText(header, "Reference native crop", (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(header, "Target; orange marks G1-exclusive pixels",
                    (left.shape[1] + 6, 19), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 0, 0), 1, cv2.LINE_AA)
        file_name = f"g1_exclusive_{rank:02d}.png"
        _save_image(out_dir / file_name, np.vstack((header, np.hstack((left, right)))))
        index.append({
            "rank_by_exclusive_mask_component_pixels": rank,
            "file": file_name,
            "exclusive_mask_component_pixels": area,
            "target_crop_xyxy_edge": [x1, y1, x2, y2],
            "candidate_interpretation": (
                "Mask-only review crop; not a GT-confirmed change event."),
        })
    return index


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous_report = json.loads(
        (HERE / "geometry_report.json").read_text(encoding="utf-8"))
    prior_lsd = json.loads(
        task04.LSD_EVIDENCE_PATH.read_text(encoding="utf-8"))["report"]
    diagnostics = json.loads(
        task04.DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
    reference = load_frame(
        task04.REFERENCE_PATH, "REFERENCE", page=4, zoom=2.)
    target = load_frame(task04.TARGET_PATH, "TARGET", page=4, zoom=2.)

    raster_started = time.perf_counter()
    raster = run_pipeline(
        reference, target,
        config=Config(**diagnostics["inputs"]["config"]))
    raster_seconds = time.perf_counter() - raster_started
    raster_counts = {
        "change_regions": len(raster["changes"]),
        "raw_changed_pixels": int(raster["manifest"]["raw_changed_pixels"]),
        "retained_changed_pixels": int(np.count_nonzero(
            raster["added_mask"] | raster["removed_mask"])),
        "suppressed_regions": len(raster["rejected_candidates"]),
    }
    if raster_counts != task04.EXPECTED_RASTER_COUNTS:
        raise RuntimeError(f"Raster baseline mismatch: {raster_counts}")

    lsd_started = time.perf_counter()
    lsd = task04.run_lsd_comparison(
        reference, target, raster["alignment_result"],
        task04.LSDSettings())
    lsd_seconds = time.perf_counter() - lsd_started
    lsd_ids = sorted(item["candidate_id"] for item in lsd["candidates"])
    prior_lsd_ids = sorted(
        item["candidate_id"] for item in prior_lsd["candidate_evidence"])
    if lsd_ids != prior_lsd_ids:
        raise RuntimeError("Task 03 LSD candidate IDs changed.")

    geometry_started = time.perf_counter()
    geometry = run_geometry_comparison(
        reference, target, raster["alignment_result"], GeometrySettings())
    geometry_seconds = time.perf_counter() - geometry_started
    prior_geometry = previous_report["geometry"]
    expected_g0 = prior_geometry["path_run"]
    if (geometry["path_run"]["candidate_count"] !=
            expected_g0["candidate_count"] or
            geometry["path_run"]["reference_observation_count"] !=
            expected_g0["reference_observation_count"] or
            geometry["path_run"]["target_observation_count"] !=
            expected_g0["target_observation_count"]):
        raise RuntimeError("Task 04 G0 observation or candidate baseline changed.")
    if (task04._array_hash(np.uint8(geometry["added_mask"])) !=
            prior_geometry["added_mask_sha256"] or
            task04._array_hash(np.uint8(geometry["removed_mask"])) !=
            prior_geometry["removed_mask_sha256"]):
        raise RuntimeError("Task 04 G0 Binary Difference masks changed.")

    shape_started = time.perf_counter()
    shapes = compare_geometry_shapes(geometry)
    shape_seconds = time.perf_counter() - shape_started

    requested = np.asarray(raster["subject_roi_mask"], dtype=bool)
    raster_mask = (
        raster["added_mask"].astype(bool) |
        raster["removed_mask"].astype(bool)) & requested
    lsd_mask = task04._draw_lsd_mask(
        target.image.shape, lsd["candidates"], geometry["coverage_mask"])
    g0_mask = geometry["added_mask"] | geometry["removed_mask"]
    g1_mask = shapes["shape_candidate_mask"]
    masks = {"R": raster_mask, "L": lsd_mask, "G0": g0_mask, "G1": g1_mask}

    pair_specs = (
        ("G1_vs_G0", "G1", "G0"),
        ("G1_vs_R", "G1", "R"),
        ("G1_vs_L", "G1", "L"),
    )
    pair_diagnostics = {}
    for name, left, right in pair_specs:
        partition = task04._pair_partition(masks[left], masks[right])
        pair_diagnostics[name] = {
            key: int(np.count_nonzero(value))
            for key, value in partition.items()
        }
        _save_image(
            OUTPUT / f"{name.lower()}_overlay.png",
            _comparison_overlay(
                target.image, masks[left], masks[right],
                _path_color(left), _path_color(right)))
        _save_image(
            OUTPUT / f"{left.lower()}_only_vs_{right.lower()}.png",
            _mask_overlay(target.image, partition["left_only"],
                          _path_color(left)))
        _save_image(
            OUTPUT / f"{right.lower()}_only_vs_{left.lower()}.png",
            _mask_overlay(target.image, partition["right_only"],
                          _path_color(right)))

    exclusive_all = g1_mask & ~raster_mask & ~lsd_mask & ~g0_mask
    _save_image(
        OUTPUT / "g1_exclusive_vs_r_l_g0.png",
        _mask_overlay(
            target.image, exclusive_all, SHAPE_COLORS["geometry_shape"]))
    union = raster_mask | lsd_mask | g0_mask | g1_mask
    union_color = np.zeros_like(target.image)
    membership_count = (
        raster_mask.astype(np.uint8) + lsd_mask.astype(np.uint8) +
        g0_mask.astype(np.uint8) + g1_mask.astype(np.uint8))
    for name, color in (
            ("R", SHAPE_COLORS["raster"]),
            ("L", SHAPE_COLORS["lsd"]),
            ("G0", SHAPE_COLORS["geometry_region"]),
            ("G1", SHAPE_COLORS["geometry_shape"])):
        union_color[masks[name] & (membership_count == 1)] = color
    union_color[membership_count >= 2] = (255, 255, 255)
    _save_image(
        OUTPUT / "r_l_g0_g1_union.png",
        cv2.addWeighted(target.image, .5, union_color, .9, 0.))

    _draw_observations(
        reference.image, geometry["reference_observations"],
        OUTPUT / "reference_shape_observations.png")
    _draw_observations(
        target.image, geometry["target_observations"],
        OUTPUT / "target_shape_observations.png")
    _save_image(
        OUTPUT / "g1_shape_change_candidates.png",
        _mask_overlay(target.image, g1_mask, SHAPE_COLORS["geometry_shape"]))
    for name, mask in shapes["attribute_masks"].items():
        _save_image(
            OUTPUT / f"g1_{name}_change.png",
            _mask_overlay(target.image, mask, ATTRIBUTE_COLORS[name]))
        _save_image(OUTPUT / f"g1_{name}_mask.png", np.uint8(mask) * 255)
    _save_image(OUTPUT / "raster_mask.png", np.uint8(raster_mask) * 255)
    _save_image(OUTPUT / "lsd_mask.png", np.uint8(lsd_mask) * 255)
    _save_image(OUTPUT / "g0_binary_region_mask.png", np.uint8(g0_mask) * 255)
    _save_image(OUTPUT / "g1_shape_candidate_mask.png", np.uint8(g1_mask) * 255)

    exclusive_counts = {
        "G1_minus_G0": int(np.count_nonzero(g1_mask & ~g0_mask)),
        "G1_minus_R": int(np.count_nonzero(g1_mask & ~raster_mask)),
        "G1_minus_L": int(np.count_nonzero(g1_mask & ~lsd_mask)),
        "G1_minus_R_L_G0": int(np.count_nonzero(exclusive_all)),
        "R_L_G0_G1_union": int(np.count_nonzero(union)),
    }
    crop_index = _save_exclusive_crops(
        reference.image, target.image, exclusive_all,
        raster["alignment_result"].target_to_reference,
        OUTPUT / "g1_exclusive_crops")
    (OUTPUT / "g1_exclusive_crops" / "index.json").write_text(
        json.dumps(crop_index, ensure_ascii=False, indent=2), encoding="utf-8")

    gt_image = cv2.imread(str(GT_IMAGE_PATH), cv2.IMREAD_COLOR)
    if gt_image is None:
        raise OSError(f"Could not read GT visual source: {GT_IMAGE_PATH}")
    gt_markers, gt_contours, gt_registration = _gt_visual_registration(
        gt_image, target.image)
    for name, mask in masks.items():
        key = {"R": "raster", "L": "lsd", "G0": "geometry_region",
               "G1": "geometry_shape"}[name]
        overlay = _mask_overlay(target.image, mask, SHAPE_COLORS[key])
        cv2.drawContours(
            overlay, gt_contours, -1, SHAPE_COLORS["gt_marker"], 2, cv2.LINE_AA)
        _save_image(OUTPUT / f"gt_events_on_{name.lower()}.png", overlay)
    _save_image(OUTPUT / "gt_target_markers_native_preview.png",
                _mask_overlay(target.image, gt_markers, SHAPE_COLORS["gt_marker"]))

    attribute_counts = {}
    for name in ATTRIBUTE_COLORS:
        attribute_counts[name] = sum(
            name in item["changed_attributes"] for item in shapes["candidates"])
    report = {
        "experiment": "Stage 06 Task 04-1 direct geometric shape comparison",
        "scope": (
            "84A page 4, same source PDFs, 2x render, existing ROI and Stage 05 "
            "alignment; isolated comparison only"),
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "baseline_preservation": {
            "raster_counts_match_task04": raster_counts == task04.EXPECTED_RASTER_COUNTS,
            "lsd_candidate_ids_match_task03": lsd_ids == prior_lsd_ids,
            "g0_candidate_count": geometry["path_run"]["candidate_count"],
            "g0_reference_observation_count":
                geometry["path_run"]["reference_observation_count"],
            "g0_target_observation_count":
                geometry["path_run"]["target_observation_count"],
            "g0_added_mask_hash": task04._array_hash(
                np.uint8(geometry["added_mask"])),
            "g0_removed_mask_hash": task04._array_hash(
                np.uint8(geometry["removed_mask"])),
            "g0_hashes_match_task04": True,
        },
        "settings": shapes["settings"],
        "raster": {"counts": raster_counts, "runtime_seconds": raster_seconds},
        "lsd": {
            "observation_counts": lsd["path_run"],
            "candidate_count": len(lsd["candidates"]),
            "runtime_seconds": lsd_seconds,
        },
        "g0": {
            "path_run": geometry["path_run"],
            "runtime_seconds": geometry_seconds,
        },
        "g1": {
            "path_run": shapes["path_run"],
            "changed_attribute_candidate_counts": attribute_counts,
            "runtime_seconds": shape_seconds,
        },
        "pixel_mask_diagnostics_only": {
            "pairwise": pair_diagnostics,
            "exclusive_and_union_pixels": exclusive_counts,
            "event_level_set_operations": "NOT_EVALUATED",
        },
        "gt_visual_review": {
            **gt_registration,
            "source_image": "GT/84A_Ground_Truth.png",
            "workbook": "GT/84A_ground_truth.xlsx",
            "event_count_in_existing_gt": 12,
            "event_level_detection_table": (
                "Manual visual review required; no pixel-overlap scoring performed."),
        },
        "crop_count": len(crop_index),
        "visualizations": [
            "reference_shape_observations.png",
            "target_shape_observations.png",
            "g1_shape_change_candidates.png",
            "g1_area_change.png",
            "g1_perimeter_change.png",
            "g1_centroid_change.png",
            "g1_contour_change.png",
            "g1_boundary_change.png",
            "g1_topology_change.png",
            "g1_exclusive_vs_r_l_g0.png",
            "r_l_g0_g1_union.png",
            "gt_events_on_r.png",
            "gt_events_on_l.png",
            "gt_events_on_g0.png",
            "gt_events_on_g1.png",
        ],
    }
    (OUTPUT / "geometry_shape_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence = {
        "report": report,
        "candidates": shapes["candidates"],
        "pair_comparisons": shapes["pair_comparisons"],
    }
    (OUTPUT / "geometry_shape_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "baseline_preservation": report["baseline_preservation"],
        "g1": report["g1"],
        "pixel_mask_diagnostics_only": report["pixel_mask_diagnostics_only"],
        "gt_visual_review": report["gt_visual_review"],
        "crop_count": len(crop_index),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
