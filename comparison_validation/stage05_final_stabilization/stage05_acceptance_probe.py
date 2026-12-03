import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
REFERENCE_NAME = "\uC790\uC774\uC0AC\uC5C5\uC2B9\uC778\uB3C4\uC11C.pdf"
TARGET_NAME = "\uC790\uC774\uC2E4\uC2DC\uB3C4\uC11C.pdf"
ROI_PATH = ROOT / "comparison_validation" / "building_roi_page4" / "building_roi.json"
PRIOR_MANIFEST = ROOT / "comparison_validation" / "building_roi_page4" / "data" / "run_manifest.json"


def _hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _hash_array(value):
    array = np.ascontiguousarray(value)
    return _hash_bytes(array.tobytes())


def _hash_json(value):
    return _hash_bytes(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))


def _nearest_neighbor_summary(points):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return {"count": len(points), "nearest_median_px": None, "nearest_min_px": None}
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    return {
        "count": len(points),
        "nearest_median_px": float(np.median(nearest)),
        "nearest_min_px": float(np.min(nearest)),
        "nearest_within_1px": int(np.count_nonzero(nearest < 1.)),
        "nearest_within_5px": int(np.count_nonzero(nearest < 5.)),
        "nearest_within_10px": int(np.count_nonzero(nearest < 10.)),
    }


def _distance_summary(distances):
    distances = np.asarray(distances, dtype=np.float64)
    return {
        "count": int(len(distances)),
        "median_px": float(np.median(distances)) if len(distances) else None,
        "min_px": float(np.min(distances)) if len(distances) else None,
        "within_1px": int(np.count_nonzero(distances < 1.)),
        "within_5px": int(np.count_nonzero(distances < 5.)),
        "within_10px": int(np.count_nonzero(distances < 10.)),
    }


def _edge_points_inside_mask(mask, points_edge):
    points = np.asarray(points_edge, dtype=np.float64).reshape(-1, 2)
    pixels = np.floor(points).astype(int)
    inside = (
        (pixels[:, 0] >= 0) & (pixels[:, 0] < mask.shape[1]) &
        (pixels[:, 1] >= 0) & (pixels[:, 1] < mask.shape[0])
    )
    result = np.zeros(len(points), dtype=bool)
    valid = np.flatnonzero(inside)
    result[valid] = mask[pixels[valid, 1], pixels[valid, 0]] > 0
    return result


def _support_overlap_matrix(source, destination, source_radii, target_radii):
    source_distance = np.linalg.norm(source[:, None, :] - source[None, :, :], axis=2)
    target_distance = np.linalg.norm(
        destination[:, None, :] - destination[None, :, :], axis=2)
    source_overlap = source_distance <= source_radii[:, None] + source_radii[None, :]
    target_overlap = target_distance <= target_radii[:, None] + target_radii[None, :]
    overlap = source_overlap | target_overlap
    np.fill_diagonal(overlap, False)
    np.fill_diagonal(source_overlap, False)
    np.fill_diagonal(target_overlap, False)
    return overlap, source_overlap, target_overlap


def _support_components(overlap):
    parent = np.arange(len(overlap), dtype=np.int64)

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    rows, columns = np.where(np.triu(overlap, 1))
    for left, right in zip(rows.tolist(), columns.tolist()):
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left
    roots = np.asarray([find(index) for index in range(len(parent))])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def _select_group_holdout(labels, target_count, minimum, seed=270119):
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    limit = len(labels) - 8
    if limit < minimum:
        return np.empty(0, dtype=np.int64), groups
    previous_sum = np.full(limit + 1, -1, dtype=np.int64)
    previous_group = np.full(limit + 1, -1, dtype=np.int64)
    previous_sum[0] = -2
    order = np.random.default_rng(seed).permutation(len(groups))
    for group_index in order:
        group_size = len(groups[group_index])
        for subtotal in range(limit - group_size, -1, -1):
            total = subtotal + group_size
            if previous_sum[subtotal] != -1 and previous_sum[total] == -1:
                previous_sum[total] = subtotal
                previous_group[total] = group_index
    candidates = [
        total for total in range(minimum, limit + 1)
        if previous_sum[total] != -1
    ]
    if not candidates:
        return np.empty(0, dtype=np.int64), groups
    selected_count = min(
        candidates,
        key=lambda count: (abs(count - target_count), count > target_count, count),
    )
    selected_groups = []
    total = selected_count
    while total:
        group_index = int(previous_group[total])
        selected_groups.append(group_index)
        total = int(previous_sum[total])
    holdout = np.sort(np.concatenate([groups[index] for index in selected_groups]))
    return holdout, groups


def _spatial_holdout_splits(source, destination, source_radii, target_radii,
                            roi, random_holdout, minimum, seed=270119):
    import time

    started = time.perf_counter()
    overlap, source_overlap, target_overlap = _support_overlap_matrix(
        source, destination, source_radii, target_radii)
    labels = _support_components(overlap)
    grouped_holdout, groups = _select_group_holdout(
        labels, len(random_holdout), minimum, seed)

    x, y, width, height = cv2.boundingRect(np.uint8(roi) * 255)
    grid_x = np.clip(((destination[:, 0] - x) / max(width, 1) * 4).astype(int), 0, 3)
    grid_y = np.clip(((destination[:, 1] - y) / max(height, 1) * 4).astype(int), 0, 3)
    cells = grid_y * 4 + grid_x
    quadrants = (grid_y // 2) * 2 + grid_x // 2
    choices_by_quadrant = []
    for quadrant in range(4):
        choices = [
            cell for cell in range(16)
            if (cell // 4 // 2) * 2 + (cell % 4 // 2) == quadrant
            and np.any((cells == cell) & (quadrants == quadrant))
        ]
        choices_by_quadrant.append(choices)

    block_candidates = []
    if all(choices_by_quadrant):
        for selected_cells in product(*choices_by_quadrant):
            holdout = np.flatnonzero(np.isin(cells, selected_cells))
            if len(holdout) < minimum or len(destination) - len(holdout) < 8:
                continue
            conflicts = overlap[holdout].any(axis=0)
            buffered = np.flatnonzero(conflicts & ~np.isin(np.arange(len(labels)), holdout))
            fit = np.setdiff1d(np.arange(len(labels)), np.concatenate([holdout, buffered]))
            if len(fit) < 8:
                continue
            score = (
                abs(len(holdout) - len(random_holdout)),
                len(buffered),
                tuple(selected_cells),
            )
            block_candidates.append((score, holdout, fit, buffered, selected_cells))
    if block_candidates:
        _, block_holdout, block_fit, buffered, selected_cells = min(
            block_candidates, key=lambda candidate: candidate[0])
    else:
        block_holdout = np.empty(0, dtype=np.int64)
        block_fit = np.empty(0, dtype=np.int64)
        buffered = np.empty(0, dtype=np.int64)
        selected_cells = []

    group_sizes = sorted((len(group) for group in groups), reverse=True)
    return {
        "overlap": overlap,
        "reference_support_overlap": source_overlap,
        "target_support_overlap": target_overlap,
        "component_labels": labels,
        "grouped_groups": groups,
        "splits": {
            "random": {
                "holdout": np.asarray(random_holdout, dtype=np.int64),
                "fit": np.setdiff1d(np.arange(len(labels)), random_holdout),
                "buffered": np.empty(0, dtype=np.int64),
            },
            "spatial_group": {
                "holdout": grouped_holdout,
                "fit": np.setdiff1d(np.arange(len(labels)), grouped_holdout),
                "buffered": np.empty(0, dtype=np.int64),
            },
            "spatial_block": {
                "holdout": block_holdout,
                "fit": block_fit,
                "buffered": buffered,
            },
        },
        "grid_cells": cells,
        "selected_block_cells": selected_cells,
        "group_summary": {
            "selection_runtime_seconds": float(time.perf_counter() - started),
            "component_count": len(groups),
            "overlap_edge_count": int(np.count_nonzero(np.triu(overlap, 1))),
            "largest_component_sizes": group_sizes[:10],
            "largest_component_fraction": (
                float(group_sizes[0] / len(labels)) if len(labels) else 0.
            ),
            "component_size_median": (
                float(np.median(group_sizes)) if group_sizes else 0.
            ),
            "support_radius_model": (
                "KeyPoint.size / (2 * detector_resize_scale), circle approximation "
                "to the ORB observation support"
            ),
            "selection_seed": seed,
            "spatial_block_grid": "4x4 normalized to requested Target ROI bounds",
            "block_buffer": (
                "Exclude any non-holdout correspondence whose approximate support "
                "overlaps a holdout support in Reference or Target"
            ),
        },
    }


def _candidate_holdout_result(name, split, source, destination, overlap, labels,
                              reference, target, roi, target_scale, config,
                              production_matrix):
    import time

    import floorplan_change.registration as registration
    from floorplan_change.coordinates import opencv_center_to_edge_transform
    from floorplan_change.difference import change_regions, difference_masks

    started = time.perf_counter()
    fit_indices = split["fit"]
    holdout = split["holdout"]
    buffered = split["buffered"]
    output = {
        "candidate": name,
        "fit_candidate_count": int(len(fit_indices)),
        "holdout_count": int(len(holdout)),
        "buffered_excluded_count": int(len(buffered)),
        "fit_holdout_index_overlap": int(np.intersect1d(fit_indices, holdout).size),
        "fit_holdout_group_overlap": int(len(np.intersect1d(
            np.unique(labels[fit_indices]), np.unique(labels[holdout])))),
        "fit_holdout_feature_support_overlap_pairs": int(
            np.count_nonzero(overlap[np.ix_(fit_indices, holdout)])),
        "fit_holdout_reference_support_overlap_pairs": int(np.count_nonzero(
            split["reference_support_overlap"][np.ix_(fit_indices, holdout)])),
        "fit_holdout_target_support_overlap_pairs": int(np.count_nonzero(
            split["target_support_overlap"][np.ix_(fit_indices, holdout)])),
        "holdout_blocks": [],
    }
    if name == "Spatial Block Holdout":
        output["holdout_blocks"] = sorted(set(
            int(cell) for cell in split.get("cells", [])))
    if len(fit_indices) < 8 or len(holdout) < config.registration_min_validation_points:
        output.update(
            validation_status="UNVERIFIED",
            alignment_status="FAILED",
            failure_reason="INSUFFICIENT_FIT_OR_HOLDOUT_CANDIDATES",
            runtime_seconds=float(time.perf_counter() - started),
        )
        return output

    cv2.setRNGSeed(270119)
    affine, inliers = cv2.estimateAffinePartial2D(
        source[fit_indices], destination[fit_indices], method=cv2.RANSAC,
        ransacReprojThreshold=(
            config.registration_validation_threshold_px / target_scale),
        maxIters=5000, confidence=.995)
    if affine is None or inliers is None or not np.isfinite(affine).all():
        output.update(
            validation_status="FAILED",
            alignment_status="FAILED",
            failure_reason="TRANSFORM_ESTIMATION_FAILED",
            runtime_seconds=float(time.perf_counter() - started),
        )
        return output

    fit_inliers = inliers.ravel().astype(bool)
    fit_source = source[fit_indices][fit_inliers]
    fit_target = destination[fit_indices][fit_inliers]
    matrix = np.vstack([affine, [0., 0., 1.]])
    fit_errors = registration._point_errors(fit_source, fit_target, matrix)
    fit_metrics = registration._error_metrics(fit_errors)
    fit_spatial = registration._spatial_metrics(fit_target, np.uint8(roi) * 255)
    fit_ratio = float(fit_inliers.mean())
    scale = float(np.linalg.norm(affine[:, 0]))
    fit_pass = (
        int(fit_inliers.sum()) >= 8 and fit_ratio >= .3 and
        fit_metrics["median_px"] <= config.registration_validation_threshold_px and
        .25 < scale < 4 and min(fit_spatial["coverage_xy"]) >= .15
    )

    validation_source = source[holdout]
    validation_target = destination[holdout]
    validation_errors = registration._point_errors(
        validation_source, validation_target, matrix)
    validation_metrics = registration._error_metrics(validation_errors)
    validation_metrics_before_ecc = dict(validation_metrics)
    selected_final_validation_metrics = None
    validation_ratio = float(np.mean(
        validation_errors <= config.registration_validation_threshold_px))
    target_spatial = registration._spatial_metrics(validation_target, np.uint8(roi) * 255)
    target_to_reference = cv2.invertAffineTransform(matrix[:2])
    projected_roi = cv2.warpAffine(
        np.uint8(roi) * 255, target_to_reference,
        (reference.shape[1], reference.shape[0]), flags=cv2.INTER_NEAREST,
        borderValue=0)
    reference_roi_membership = _edge_points_inside_mask(
        projected_roi, source[holdout] + .5)
    reference_spatial = registration._spatial_metrics(
        source[holdout][reference_roi_membership], projected_roi)
    fit_reference_roi_membership = _edge_points_inside_mask(
        projected_roi, fit_source + .5)
    fit_reference_spatial = registration._spatial_metrics(
        fit_source[fit_reference_roi_membership], projected_roi)
    enough_spatial = (
        min(target_spatial["coverage_xy"]) >=
        config.registration_validation_min_spatial_coverage and
        target_spatial["occupied_grid_cells"] >=
        config.registration_validation_min_spatial_cells
    )
    independently_verified = (
        len(holdout) >= config.registration_min_validation_points and
        validation_metrics["median_px"] <= config.registration_validation_threshold_px and
        validation_ratio >= config.registration_validation_min_inlier_ratio and
        enough_spatial
    )
    validation_status = (
        "VERIFIED" if independently_verified else
        "FAILED" if len(holdout) else "UNVERIFIED"
    )
    ecc_metrics = {
        "attempted": False, "accepted": False,
        "reason": "not_used_validation_failed_or_unavailable",
        "raw_candidate_matrix_center": None,
    }
    if fit_pass and independently_verified:
        matrix, _, ecc_metrics = registration._refine(
            reference, target, matrix, np.uint8(roi) * 255,
            validation_source, validation_target,
            config.registration_validation_threshold_px)
        final_validation_errors = registration._point_errors(
            validation_source, validation_target, matrix)
        validation_metrics["final"] = registration._error_metrics(
            final_validation_errors)
        selected_final_validation_metrics = validation_metrics["final"]
        if validation_metrics["final"]["median_px"] > config.registration_validation_threshold_px:
            validation_status = "FAILED"
    elif not fit_pass:
        validation_status = "FAILED"

    support = np.zeros(roi.shape, dtype=np.uint8)
    reliable = np.zeros_like(support)
    comparable = np.zeros_like(support)
    aligned = None
    raw_counts = None
    retained_counts = None
    region_count = None
    suppressed_count = None
    reliability_source = None
    if validation_status != "FAILED":
        width, height = target.shape[1], target.shape[0]
        aligned = cv2.warpAffine(
            reference, matrix[:2], (width, height),
            borderValue=(255, 255, 255))
        overlap_mask = cv2.warpAffine(
            np.full(reference.shape[:2], 255, np.uint8), matrix[:2],
            (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
        overlap_mask = np.uint8(overlap_mask == 255) * 255
        radius = config.pixel_tolerance + 1
        support = cv2.erode(
            overlap_mask, np.ones((2 * radius + 1,) * 2, np.uint8),
            borderValue=255)
        reliable = support.copy()
        comparable = cv2.bitwise_and(
            cv2.bitwise_and(support, reliable), np.uint8(roi) * 255)
        reliability_source = (
            "HELD_OUT_GEOMETRIC_VALIDATION" if validation_status == "VERIFIED"
            else "RANSAC_FIT_ONLY_UNVERIFIED"
        )
        if comparable.any():
            added, removed = difference_masks(
                aligned, target, comparable, config)
            regions, kept_added, kept_removed, suppressed = change_regions(
                added, removed, comparable, config)
            raw_counts = int(np.count_nonzero(added | removed))
            retained_counts = int(np.count_nonzero(kept_added | kept_removed))
            region_count = len(regions)
            suppressed_count = len(suppressed)

    matrix_edge = opencv_center_to_edge_transform(matrix)
    production_edge = opencv_center_to_edge_transform(production_matrix)
    h, w = reference.shape[:2]
    corners = np.asarray([[0., 0.], [w, 0.], [w, h], [0., h]])
    corner_displacement = np.linalg.norm(
        corners @ matrix_edge[:2, :2].T + matrix_edge[:2, 2] -
        corners @ production_edge[:2, :2].T - production_edge[:2, 2],
        axis=1)
    fit_inlier_indices = fit_indices[fit_inliers]
    if len(fit_inlier_indices):
        source_distance = np.linalg.norm(
            source[holdout, None, :] - source[fit_inlier_indices][None, :, :], axis=2)
        target_distance = np.linalg.norm(
            destination[holdout, None, :] -
            destination[fit_inlier_indices][None, :, :], axis=2)
        nearest_source = source_distance.min(axis=1)
        nearest_target = target_distance.min(axis=1)
    else:
        nearest_source = nearest_target = np.empty(0)
    output.update({
        "validation_status": validation_status,
        "alignment_status": (
            "FAILED" if validation_status == "FAILED" else
            "SUCCESS" if np.count_nonzero(comparable) == np.count_nonzero(roi)
            else "PARTIAL"
        ),
        "reliability_source": reliability_source,
        "fit_inlier_count": int(fit_inliers.sum()),
        "fit_inlier_ratio": fit_ratio,
        "fit_residual_px": fit_metrics,
        "fit_spatial_distribution_reference": fit_reference_spatial,
        "fit_reference_points_inside_projected_roi": int(
            np.count_nonzero(fit_reference_roi_membership)),
        "fit_reference_fraction_inside_projected_roi": float(
            np.mean(fit_reference_roi_membership) if len(fit_source) else 0.),
        "fit_spatial_distribution_target": fit_spatial,
        "holdout_residual_before_ecc_px": validation_metrics_before_ecc,
        "holdout_residual_selected_final_px": selected_final_validation_metrics,
        "holdout_residual_raw_ecc_candidate_px": ecc_metrics.get(
            "independent_validation_after"),
        "validation_inlier_ratio_before_ecc": validation_ratio,
        "validation_outlier_count_before_ecc": int(
            np.count_nonzero(validation_errors > config.registration_validation_threshold_px)),
        "holdout_spatial_distribution_reference": reference_spatial,
        "holdout_reference_points_inside_projected_roi": int(
            np.count_nonzero(reference_roi_membership)),
        "holdout_reference_fraction_inside_projected_roi": float(
            np.mean(reference_roi_membership) if len(holdout) else 0.),
        "holdout_spatial_distribution_target": target_spatial,
        "feature_support_nearest_fit_inlier_reference": _distance_summary(nearest_source),
        "feature_support_nearest_fit_inlier_target": _distance_summary(nearest_target),
        "matrix_reference_to_target_pixel_center": matrix.tolist(),
        "matrix_reference_to_target_pixel_edge": matrix_edge.tolist(),
        "corner_displacement_vs_production_max_px": float(corner_displacement.max()),
        "support_coverage_of_requested_roi": float(
            np.count_nonzero(support & np.uint8(roi)) /
            max(np.count_nonzero(roi), 1)),
        "comparable_coverage_of_requested_roi": float(
            np.count_nonzero(comparable) / max(np.count_nonzero(roi), 1)),
        "ecc": {
            "attempted": bool(ecc_metrics.get("attempted", False)),
            "accepted": bool(ecc_metrics.get("accepted", False)),
            "used_for_model_selection": bool(ecc_metrics.get("attempted", False)),
            "initial_matrix_center": np.vstack([affine, [0., 0., 1.]]).tolist(),
            "raw_candidate_matrix_center": ecc_metrics.get("raw_candidate_matrix_center"),
            "selected_final_matrix_center": matrix.tolist(),
            "metrics": ecc_metrics,
        },
        "raw_changed_pixels": raw_counts,
        "retained_changed_pixels": retained_counts,
        "change_regions": region_count,
        "suppressed_regions": suppressed_count,
        "difference_result_status": (
            "computed" if raw_counts is not None else "not_run_without_comparable_area"
        ),
        "runtime_seconds": float(time.perf_counter() - started),
    })
    return output


def _spatial_holdout_comparison(detail, record, config):
    from floorplan_change import Config, run_pipeline
    from floorplan_change.registration import AlignmentError

    feature_by_label = detail["feature_by_label"]
    reference = detail["reference"]
    target = detail["target"]
    reference_points = feature_by_label["reference"]["points"]
    target_points = feature_by_label["target"]["points"]
    reference_scale = feature_by_label["reference"]["scale"]
    target_scale = feature_by_label["target"]["scale"]
    matches = detail["good"]
    source = np.asarray([
        reference_points[match.queryIdx].pt for match in matches
    ], dtype=np.float64) / reference_scale
    destination = np.asarray([
        target_points[match.trainIdx].pt for match in matches
    ], dtype=np.float64) / target_scale
    source_radii = np.asarray([
        reference_points[match.queryIdx].size / (2. * reference_scale)
        for match in matches
    ], dtype=np.float64)
    target_radii = np.asarray([
        target_points[match.trainIdx].size / (2. * target_scale)
        for match in matches
    ], dtype=np.float64)
    splits = _spatial_holdout_splits(
        source, destination, source_radii, target_radii,
        detail["roi"] > 0, detail["holdout"],
        config.registration_min_validation_points)
    output = {}
    production_matrix = detail["matrix_center"]
    for label, key in (
        ("Existing Random Holdout", "random"),
        ("Spatial Group Holdout", "spatial_group"),
        ("Spatial Block Holdout", "spatial_block"),
    ):
        split = dict(splits["splits"][key])
        split["reference_support_overlap"] = splits["reference_support_overlap"]
        split["target_support_overlap"] = splits["target_support_overlap"]
        if key == "spatial_block":
            split["cells"] = splits["selected_block_cells"]
        output[key] = _candidate_holdout_result(
            label, split, source, destination, splits["overlap"],
            splits["component_labels"], reference, target, detail["roi"] > 0,
            target_scale, config, production_matrix)
    output["support_group_analysis"] = splits["group_summary"]
    output["production_random_baseline"] = {
        "alignment_status": record["alignment_status"],
        "validation_status": record["validation_status"],
        "reliability_source": record["reliability_source"],
        "comparison_coverage": record["comparison_coverage"],
        "fit_candidate_count": record["fit_count"],
        "fit_inlier_count": record["fit_inlier_count"],
        "holdout_count": record["holdout_count"],
        "raw_changed_pixels": record["counts"]["raw_changed_pixels"],
        "retained_changed_pixels": record["counts"]["retained_changed_pixels"],
        "suppressed_regions": record["counts"]["suppressed_regions"],
        "matrix_pixel_edge_r2t": record["matrix_pixel_edge_r2t"],
    }
    feature_poor_case = {
        "name": "existing_feature_poor_regression_fixture",
        "reference": np.full((100, 120, 3), 255, dtype=np.uint8),
        "target": np.zeros((100, 120, 3), dtype=np.uint8),
    }
    feature_poor_config = Config(roi=(0., 0., 1., 1.))
    try:
        run_pipeline(
            feature_poor_case["reference"], feature_poor_case["target"],
            config=feature_poor_config)
    except AlignmentError as error:
        output["feature_poor_smoke"] = {
            "fixture": feature_poor_case["name"],
            "pipeline_failure_reason_codes": list(error.reason_codes),
            "candidate_split_feasibility": _synthetic_split_feasibility(
                feature_poor_case, feature_poor_config),
            "interpretation": (
                "No spatial holdout can be formed without mutual correspondences; "
                "the existing explicit failure behavior is preserved."
            ),
        }
    else:
        raise RuntimeError("The feature-poor regression fixture unexpectedly aligned.")
    return output


def _keypoint_evidence(keypoint, scale, descriptor):
    center = np.asarray(keypoint.pt, dtype=np.float64) / scale
    size = float(keypoint.size / scale)
    return {
        "position_pixel_center_native_xy": center.tolist(),
        "position_pixel_edge_native_xy": (center + .5).tolist(),
        "size_detector_px": float(keypoint.size),
        "size_native_px": size,
        "support_radius_native_px_approx": size / 2.,
        "pyramid_octave": int(keypoint.octave),
        "angle_deg": float(keypoint.angle),
        "response": float(keypoint.response),
        "descriptor_sha256": _hash_array(descriptor),
    }


def _local_feature_density(keypoints, scale, index):
    centers = np.asarray([point.pt for point in keypoints], dtype=np.float64) / scale
    radii = np.asarray([point.size for point in keypoints], dtype=np.float64) / (2. * scale)
    center = centers[index]
    radius = radii[index]
    distances = np.linalg.norm(centers - center, axis=1)
    overlaps = distances <= radius + radii
    overlaps[index] = False
    return {
        "overlapping_support_keypoints": int(np.count_nonzero(overlaps)),
        "nearest_other_keypoint_center_px": (
            float(np.min(distances[np.arange(len(distances)) != index]))
            if len(distances) > 1 else None
        ),
    }


def _load_inputs():
    from floorplan_change import Config
    from floorplan_change.ui.pdf_loader import load_frame

    with PRIOR_MANIFEST.open(encoding="utf-8") as stream:
        prior = json.load(stream)
    config = Config(**prior["config"])
    reference = load_frame(ROOT / "source_drawings" / REFERENCE_NAME,
                           "REFERENCE", page=4, zoom=2.)
    target = load_frame(ROOT / "source_drawings" / TARGET_NAME,
                        "TARGET", page=4, zoom=2.)
    return reference, target, config, prior


def _feature_hash(points, descriptors, scale):
    keypoints = np.asarray([
        [point.pt[0], point.pt[1], point.size, point.angle,
         point.response, point.octave, point.class_id]
        for point in points
    ], dtype=np.float64)
    return {
        "count": len(points),
        "keypoints_sha256": _hash_array(keypoints),
        "descriptors_sha256": _hash_array(descriptors) if descriptors is not None else None,
        "scale": float(scale),
    }


class _MatcherProxy:
    def __init__(self, matcher, state):
        self._matcher = matcher
        self._state = state

    def knnMatch(self, query, train, k=2, *args, **kwargs):
        groups = self._matcher.knnMatch(query, train, k=k, *args, **kwargs)
        records = [
            [[int(match.queryIdx), int(match.trainIdx), float(match.distance)]
             for match in group]
            for group in groups
        ]
        call_name = "forward" if not self._state["matcher_calls"] else "reverse"
        best_ties = sum(
            len(group) > 1 and group[0].distance == group[1].distance
            for group in groups
        )
        self._state["matcher_calls"].append({
            "direction": call_name,
            "query_count": int(query.shape[0]),
            "train_count": int(train.shape[0]),
            "k": int(k),
            "groups": groups,
            "records": records,
            "order_sha256": _hash_json(records),
            "best_second_ties": int(best_ties),
        })
        return groups


def _run_once(reference, target, config, include_outliers=False):
    import floorplan_change.pipeline as pipeline
    import floorplan_change.registration as registration
    from floorplan_change import run_pipeline
    from floorplan_change.coordinates import opencv_center_to_edge_transform
    from floorplan_change.roi import roi_mask

    state = {
        "feature_calls": [],
        "matcher_calls": [],
        "validation_indices": None,
        "ransac": [],
        "ecc": [],
        "raw_difference": [],
    }
    original_features = registration._features
    original_matcher = registration.cv2.BFMatcher
    original_validation_indices = registration._validation_indices
    original_estimator = registration.cv2.estimateAffinePartial2D
    original_refine = registration._refine
    original_difference = pipeline.difference_masks

    def features(image, mask=None):
        points, descriptors, scale = original_features(image, mask)
        label = "reference" if not state["feature_calls"] else "target"
        state["feature_calls"].append({
            "label": label,
            "hashes": _feature_hash(points, descriptors, scale),
            "points": points,
            "descriptors": descriptors,
            "scale": scale,
        })
        return points, descriptors, scale

    def matcher(*args, **kwargs):
        return _MatcherProxy(original_matcher(*args, **kwargs), state)

    def validation_indices(match_count, minimum):
        indices = original_validation_indices(match_count, minimum)
        state["validation_indices"] = indices.copy()
        return indices

    def estimator(source, destination, *args, **kwargs):
        affine, inliers = original_estimator(source, destination, *args, **kwargs)
        state["ransac"].append({
            "source": np.asarray(source).copy(),
            "destination": np.asarray(destination).copy(),
            "affine": None if affine is None else np.asarray(affine).copy(),
            "inliers": None if inliers is None else np.asarray(inliers).copy(),
            "kwargs": {key: value for key, value in kwargs.items()},
        })
        return affine, inliers

    def refine(*args, **kwargs):
        initial = np.asarray(args[2]).copy()
        output = original_refine(*args, **kwargs)
        state["ecc"].append({
            "initial_matrix": initial,
            "final_matrix": np.asarray(output[0]).copy(),
            "accepted": bool(output[1]),
            "metrics": output[2],
            "validation_source": np.asarray(args[4]).copy(),
            "validation_target": np.asarray(args[5]).copy(),
        })
        return output

    def difference(reference_image, target_image, valid, cfg):
        added, removed = original_difference(reference_image, target_image, valid, cfg)
        state["raw_difference"].append({
            "added_sha256": _hash_array(added),
            "removed_sha256": _hash_array(removed),
            "combined_sha256": _hash_array(added | removed),
            "added_pixels": int(np.count_nonzero(added)),
            "removed_pixels": int(np.count_nonzero(removed)),
        })
        return added, removed

    registration._features = features
    registration.cv2.BFMatcher = matcher
    registration._validation_indices = validation_indices
    registration.cv2.estimateAffinePartial2D = estimator
    registration._refine = refine
    pipeline.difference_masks = difference
    try:
        result = run_pipeline(reference, target, config=config)
    finally:
        registration._features = original_features
        registration.cv2.BFMatcher = original_matcher
        registration._validation_indices = original_validation_indices
        registration.cv2.estimateAffinePartial2D = original_estimator
        registration._refine = original_refine
        pipeline.difference_masks = original_difference

    if len(state["feature_calls"]) != 2 or len(state["matcher_calls"]) != 2:
        raise RuntimeError("The expected ORB and bidirectional matcher calls were not observed.")
    if len(state["ransac"]) != 1:
        raise RuntimeError("Expected exactly one RANSAC estimate per pipeline run.")

    feature_by_label = {call["label"]: call for call in state["feature_calls"]}
    reference_points = feature_by_label["reference"]["points"]
    target_points = feature_by_label["target"]["points"]
    reference_scale = feature_by_label["reference"]["scale"]
    target_scale = feature_by_label["target"]["scale"]
    forward_groups, reverse_groups = [
        call["groups"] for call in state["matcher_calls"]
    ]
    reverse_good = {
        (group[0].trainIdx, group[0].queryIdx)
        for group in reverse_groups
        if len(group) == 2 and group[0].distance < .75 * group[1].distance
    }
    good = [
        group[0] for group in forward_groups
        if len(group) == 2 and group[0].distance < .75 * group[1].distance
        and (group[0].queryIdx, group[0].trainIdx) in reverse_good
    ]
    holdout = state["validation_indices"]
    if holdout is None:
        raise RuntimeError("The validation split was not observed.")
    fit_indices = np.asarray(
        [index for index in range(len(good)) if index not in set(holdout.tolist())],
        dtype=np.int64)
    if np.intersect1d(fit_indices, holdout).size:
        raise RuntimeError("Fit and holdout correspondence indices overlap.")
    ransac = state["ransac"][0]
    fit_inliers = ransac["inliers"].ravel().astype(bool)
    matrix_center = np.vstack([ransac["affine"], [0., 0., 1.]])
    final_matrix_center = np.vstack([
        result["alignment"]["matrix"][0],
        result["alignment"]["matrix"][1],
        [0., 0., 1.],
    ])
    final_matrix_edge = opencv_center_to_edge_transform(final_matrix_center)
    roi = roi_mask(target.image.shape, config.roi, config.roi_polygon) > 0
    target_to_reference_center = cv2.invertAffineTransform(final_matrix_center[:2])
    projected_reference_roi = cv2.warpAffine(
        np.uint8(roi) * 255,
        target_to_reference_center,
        (reference.image.shape[1], reference.image.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    ) > 0

    fit_inlier_source = np.asarray([
        reference_points[good[index].queryIdx].pt for index in fit_indices[fit_inliers]
    ], dtype=np.float64) / reference_scale
    fit_inlier_target = np.asarray([
        target_points[good[index].trainIdx].pt for index in fit_indices[fit_inliers]
    ], dtype=np.float64) / target_scale
    holdout_source = np.asarray([
        reference_points[good[index].queryIdx].pt for index in holdout
    ], dtype=np.float64) / reference_scale
    holdout_target = np.asarray([
        target_points[good[index].trainIdx].pt for index in holdout
    ], dtype=np.float64) / target_scale
    holdout_to_fit_source = np.linalg.norm(
        holdout_source[:, None, :] - fit_inlier_source[None, :, :], axis=2).min(axis=1)
    holdout_to_fit_target = np.linalg.norm(
        holdout_target[:, None, :] - fit_inlier_target[None, :, :], axis=2).min(axis=1)
    holdout_nearest_source = np.linalg.norm(
        holdout_source[:, None, :] - holdout_source[None, :, :], axis=2)
    holdout_nearest_target = np.linalg.norm(
        holdout_target[:, None, :] - holdout_target[None, :, :], axis=2)
    np.fill_diagonal(holdout_nearest_source, np.inf)
    np.fill_diagonal(holdout_nearest_target, np.inf)
    holdout_spatial = registration._spatial_metrics(holdout_target, np.uint8(roi) * 255)
    reference_roi_membership = _edge_points_inside_mask(
        projected_reference_roi, holdout_source + .5)
    holdout_reference_spatial = registration._spatial_metrics(
        holdout_source[reference_roi_membership],
        np.uint8(projected_reference_roi) * 255)
    holdout_locality = {
        "reference_nearest_neighbor": _nearest_neighbor_summary(holdout_source),
        "target_nearest_neighbor": _nearest_neighbor_summary(holdout_target),
        "reference_duplicate_coordinates": int(
            len(holdout_source) - len(np.unique(np.round(holdout_source, 6), axis=0))),
        "target_duplicate_coordinates": int(
            len(holdout_target) - len(np.unique(np.round(holdout_target, 6), axis=0))),
        "fit_holdout_overlap_count": int(np.intersect1d(fit_indices, holdout).size),
        "fit_inlier_count": int(fit_inliers.sum()),
        "holdout_to_fit_inlier_reference": _distance_summary(holdout_to_fit_source),
        "holdout_to_fit_inlier_target": _distance_summary(holdout_to_fit_target),
        "holdout_spatial_distribution": holdout_spatial,
        "holdout_spatial_distribution_reference": holdout_reference_spatial,
        "holdout_reference_points_inside_projected_roi": int(
            np.count_nonzero(reference_roi_membership)),
        "holdout_reference_fraction_inside_projected_roi": (
            float(np.mean(reference_roi_membership)) if len(holdout_source) else 0.
        ),
    }
    outliers = []
    if include_outliers:
        for good_index in holdout.tolist():
            match = good[good_index]
            source_center = np.asarray(reference_points[match.queryIdx].pt) / reference_scale
            target_center = np.asarray(target_points[match.trainIdx].pt) / target_scale
            source_edge = source_center + .5
            target_edge = target_center + .5
            projected_edge = source_edge @ final_matrix_edge[:2, :2].T + final_matrix_edge[:2, 2]
            residual = float(np.linalg.norm(projected_edge - target_edge))
            if residual <= config.registration_validation_threshold_px:
                continue
            forward_group = forward_groups[match.queryIdx]
            reverse_group = reverse_groups[match.trainIdx]
            ratio_forward = float(forward_group[0].distance / forward_group[1].distance)
            ratio_reverse = float(reverse_group[0].distance / reverse_group[1].distance)
            source_nearest = np.linalg.norm(fit_inlier_source - source_center, axis=1)
            target_nearest = np.linalg.norm(fit_inlier_target - target_center, axis=1)
            fit_inlier_indices = fit_indices[fit_inliers]
            source_fit_radii = np.asarray([
                reference_points[good[index].queryIdx].size / (2. * reference_scale)
                for index in fit_inlier_indices
            ], dtype=np.float64)
            target_fit_radii = np.asarray([
                target_points[good[index].trainIdx].size / (2. * target_scale)
                for index in fit_inlier_indices
            ], dtype=np.float64)
            source_radius = reference_points[match.queryIdx].size / (2. * reference_scale)
            target_radius = target_points[match.trainIdx].size / (2. * target_scale)
            source_support_overlap = source_nearest <= source_radius + source_fit_radii
            target_support_overlap = target_nearest <= target_radius + target_fit_radii
            nearest_source_fit = int(np.argmin(source_nearest))
            nearest_target_fit = int(np.argmin(target_nearest))
            nearest_source_fit_match = good[fit_inlier_indices[nearest_source_fit]]
            nearest_target_fit_match = good[fit_inlier_indices[nearest_target_fit]]
            reference_projected_roi_inside = bool(
                _edge_points_inside_mask(
                    projected_reference_roi, source_edge[None, :])[0])
            target_inside = bool(
                _edge_points_inside_mask(roi, target_edge[None, :])[0])
            projected_inside = bool(
                _edge_points_inside_mask(roi, projected_edge[None, :])[0])
            outliers.append({
                "holdout_index": int(good_index),
                "query_index": int(match.queryIdx),
                "train_index": int(match.trainIdx),
                "reference_pixel_edge_xy": source_edge.tolist(),
                "target_pixel_edge_xy": target_edge.tolist(),
                "projected_reference_pixel_edge_xy": projected_edge.tolist(),
                "reprojection_residual_px": residual,
                "descriptor_distance": float(match.distance),
                "forward_second_distance": float(forward_group[1].distance),
                "forward_ratio": ratio_forward,
                "forward_ratio_pass": bool(ratio_forward < .75),
                "reverse_second_distance": float(reverse_group[1].distance),
                "reverse_ratio": ratio_reverse,
                "reverse_ratio_pass": bool(ratio_reverse < .75),
                "bidirectional_match_pass": True,
                "ransac_fit_member": False,
                "used_for_ecc_model_selection": bool(
                    result["alignment"].get("ecc", {}).get("attempted", False)),
                "reference_observed_feature": _keypoint_evidence(
                    reference_points[match.queryIdx], reference_scale,
                    feature_by_label["reference"]["descriptors"][match.queryIdx]),
                "target_observed_feature": _keypoint_evidence(
                    target_points[match.trainIdx], target_scale,
                    feature_by_label["target"]["descriptors"][match.trainIdx]),
                "reference_local_feature_density": _local_feature_density(
                    reference_points, reference_scale, match.queryIdx),
                "target_local_feature_density": _local_feature_density(
                    target_points, target_scale, match.trainIdx),
                "requested_target_roi_contains_target_observation": target_inside,
                "requested_target_roi_contains_projected_reference": projected_inside,
                "projected_reference_roi_contains_reference_observation":
                    reference_projected_roi_inside,
                "nearest_fit_inlier_reference_px": float(source_nearest.min()),
                "nearest_fit_inlier_target_px": float(target_nearest.min()),
                "nearby_fit_inliers_within_10px": int(np.count_nonzero(target_nearest <= 10)),
                "nearby_fit_inliers_within_25px": int(np.count_nonzero(target_nearest <= 25)),
                "nearby_fit_inliers_within_50px": int(np.count_nonzero(target_nearest <= 50)),
                "fit_inlier_reference_feature_support_overlaps": int(
                    np.count_nonzero(source_support_overlap)),
                "fit_inlier_target_feature_support_overlaps": int(
                    np.count_nonzero(target_support_overlap)),
                "nearest_reference_fit_feature": _keypoint_evidence(
                    reference_points[nearest_source_fit_match.queryIdx], reference_scale,
                    feature_by_label["reference"]["descriptors"][
                        nearest_source_fit_match.queryIdx]),
                "nearest_target_fit_feature": _keypoint_evidence(
                    target_points[nearest_target_fit_match.trainIdx], target_scale,
                    feature_by_label["target"]["descriptors"][
                        nearest_target_fit_match.trainIdx]),
                "visual_cause": "UNASSESSED_PENDING_CROP_REVIEW",
            })

    alignment = result["alignment_result"]
    ecc_metrics = result["alignment"].get("ecc", {})
    raw_ecc_candidate = ecc_metrics.get("raw_candidate_matrix_center")
    initial_ecc_matrix = (
        state["ecc"][0]["initial_matrix"] if state["ecc"] else matrix_center
    )
    selected_ecc_matrix = (
        state["ecc"][0]["final_matrix"] if state["ecc"] else final_matrix_center
    )
    stage_hashes = {
        "input_reference": _hash_array(reference.image),
        "input_target": _hash_array(target.image),
        "reference_features": _hash_json(feature_by_label["reference"]["hashes"]),
        "target_features": _hash_json(feature_by_label["target"]["hashes"]),
        "forward_knn_order": state["matcher_calls"][0]["order_sha256"],
        "reverse_knn_order": state["matcher_calls"][1]["order_sha256"],
        "mutual_ratio_match_order": _hash_json([
            [int(match.queryIdx), int(match.trainIdx), float(match.distance)]
            for match in good
        ]),
        "holdout_indices": _hash_array(holdout),
        "fit_input_pairs": _hash_array(np.column_stack([
            ransac["source"], ransac["destination"]
        ])),
        "ransac_inlier_mask": _hash_array(ransac["inliers"]),
        "ransac_matrix_center": _hash_array(matrix_center),
        "ecc_initial_matrix_center": _hash_array(initial_ecc_matrix),
        "ecc_raw_candidate_matrix_center": (
            _hash_array(raw_ecc_candidate) if raw_ecc_candidate is not None else None
        ),
        "ecc_selected_final_matrix_center": _hash_array(selected_ecc_matrix),
        "ecc_decision_metrics": _hash_json(ecc_metrics),
        "projected_reference_roi": _hash_array(projected_reference_roi),
        "selected_matrix_pixel_edge_r2t": _hash_array(alignment.matrix_r2t),
        "selected_matrix_pixel_edge_t2r": _hash_array(alignment.matrix_t2r),
        "aligned_reference": _hash_array(result["aligned_reference"]),
        "support_mask": _hash_array(result["support_mask"]),
        "reliable_mask": _hash_array(result["reliable_mask"]),
        "comparable_mask": _hash_array(result["comparison_mask"]),
        "uncompared_mask": _hash_array(result["uncompared_mask"]),
        "raw_added_difference": state["raw_difference"][0]["added_sha256"],
        "raw_removed_difference": state["raw_difference"][0]["removed_sha256"],
        "raw_difference_combined": state["raw_difference"][0]["combined_sha256"],
        "retained_added_mask": _hash_array(result["added_mask"]),
        "retained_removed_mask": _hash_array(result["removed_mask"]),
        "change_regions_order": _hash_json(result["changes"]),
        "suppressed_regions_order": _hash_json(result["rejected_candidates"]),
    }
    record = {
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": int(cv2.getNumThreads()),
            "opencv_opencl": bool(cv2.ocl.useOpenCL()),
        },
        "reference_sha256": reference.source_sha256,
        "target_sha256": target.source_sha256,
        "rendered_reference_sha256": stage_hashes["input_reference"],
        "rendered_target_sha256": stage_hashes["input_target"],
        "feature_calls": [
            {key: value for key, value in call.items() if key != "points" and key != "descriptors"}
            for call in state["feature_calls"]
        ],
        "matcher_calls": [
            {key: value for key, value in call.items()
             if key not in ("groups", "records")}
            for call in state["matcher_calls"]
        ],
        "mutual_ratio_match_count": len(good),
        "mutual_ratio_matches_with_equal_best_second_distance": int(sum(
            call["best_second_ties"] for call in state["matcher_calls"])),
        "holdout_count": len(holdout),
        "holdout_indices": holdout.tolist(),
        "fit_count": len(fit_indices),
        "fit_inlier_count": int(fit_inliers.sum()),
        "fit_inlier_ratio": float(fit_inliers.mean()),
        "ransac_parameters": ransac["kwargs"],
        "ransac_input_source_sha256": _hash_array(ransac["source"]),
        "ransac_input_target_sha256": _hash_array(ransac["destination"]),
        "ransac_matrix_center": matrix_center.tolist(),
        "ransac_inlier_mask_sha256": _hash_array(ransac["inliers"]),
        "ecc": {
            "attempted": bool(ecc_metrics.get("attempted", False)),
            "accepted": bool(ecc_metrics.get("accepted", False)),
            "reason": ecc_metrics.get("reason"),
            "raw_candidate_available": raw_ecc_candidate is not None,
            "raw_candidate_matrix_center": raw_ecc_candidate,
            "selected_final_matrix_center": selected_ecc_matrix.tolist(),
            "metrics": ecc_metrics,
            "initial_matrix_sha256": stage_hashes["ecc_initial_matrix_center"],
            "raw_candidate_matrix_sha256": stage_hashes[
                "ecc_raw_candidate_matrix_center"],
            "selected_final_matrix_sha256": stage_hashes[
                "ecc_selected_final_matrix_center"],
        },
        "matrix_pixel_edge_r2t": alignment.matrix_r2t.tolist(),
        "matrix_pixel_edge_t2r": alignment.matrix_t2r.tolist(),
        "alignment_status": alignment.status,
        "validation_status": alignment.validation_status,
        "reliability_source": alignment.reliability_source,
        "comparison_coverage": float(
            result["alignment"].get("comparison_coverage", 0.)),
        "independent_validation_metrics": alignment.independent_validation_metrics,
        "holdout_used_for_model_selection": bool(
            result["alignment"].get("ecc", {}).get("attempted", False)),
        "holdout_locality": holdout_locality,
        "stage_hashes": stage_hashes,
        "change_regions": result["changes"],
        "suppressed_regions": result["rejected_candidates"],
        "counts": {
            "raw_changed_pixels": result["manifest"]["raw_changed_pixels"],
            "retained_changed_pixels": result["manifest"]["changed_pixels"],
            "suppressed_regions": result["manifest"]["suppressed_regions"],
            "change_regions": result["manifest"]["change_count"],
        },
        "outliers": outliers,
    }
    return record, {
        "reference": reference.image,
        "target": target.image,
        "roi": roi.astype(np.uint8),
        "feature_by_label": feature_by_label,
        "good": good,
        "holdout": holdout,
        "fit_indices": fit_indices,
        "fit_inliers": fit_inliers,
        "matrix_edge": final_matrix_edge,
        "matrix_center": final_matrix_center,
        "projected_reference_roi": projected_reference_roi.astype(np.uint8),
        "outliers": outliers,
    }


def _write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Unable to encode diagnostic image: " + str(path))
    encoded.tofile(str(path))


def _write_visual_diagnostics(detail):
    reference = detail["reference"]
    target = detail["target"]
    roi = detail["roi"]
    feature_by_label = detail["feature_by_label"]
    reference_points = feature_by_label["reference"]["points"]
    target_points = feature_by_label["target"]["points"]
    reference_scale = feature_by_label["reference"]["scale"]
    target_scale = feature_by_label["target"]["scale"]
    good = detail["good"]
    holdout_set = set(detail["holdout"].tolist())
    fit_indices = detail["fit_indices"]
    fit_inliers = detail["fit_inliers"]
    overlay = target.copy()
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
    outlier_indices = {item["holdout_index"] for item in detail["outliers"]}
    fit_mask = np.zeros(len(good), dtype=bool)
    fit_mask[fit_indices] = fit_inliers
    for index, match in enumerate(good):
        point = np.asarray(target_points[match.trainIdx].pt) / target_scale
        xy = tuple(np.rint(point).astype(int))
        if fit_mask[index]:
            cv2.circle(overlay, xy, 1, (0, 200, 0), -1)
        elif index in holdout_set and index in outlier_indices:
            cv2.drawMarker(overlay, xy, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 13, 2)
        elif index in holdout_set:
            cv2.circle(overlay, xy, 3, (255, 100, 0), 1)
    cv2.putText(overlay, "RANSAC inliers: green | holdout inliers: blue | holdout outliers: red",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(overlay, "RANSAC inliers: green | holdout inliers: blue | holdout outliers: red",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
    _write_image(OUTPUT / "holdout_outliers_overlay.png", overlay)

    for ordinal, outlier in enumerate(detail["outliers"], 1):
        query_index = outlier["query_index"]
        train_index = outlier["train_index"]
        source = np.asarray(reference_points[query_index].pt) / reference_scale
        observed = np.asarray(target_points[train_index].pt) / target_scale
        projected = (np.asarray(outlier["projected_reference_pixel_edge_xy"]) - .5)

        centers = (source, observed, projected)
        images = (reference, target, target)
        labels = ("REFERENCE OBSERVED", "TARGET OBSERVED", "TARGET PREDICTED")
        panels = []
        radius = 64
        for center, image, label in zip(centers, images, labels):
            cx, cy = np.rint(center).astype(int)
            x1, y1 = max(0, cx-radius), max(0, cy-radius)
            x2, y2 = min(image.shape[1], cx+radius+1), min(image.shape[0], cy+radius+1)
            crop = image[y1:y2, x1:x2].copy()
            local = (int(cx-x1), int(cy-y1))
            color = (0, 0, 255) if label != "TARGET PREDICTED" else (0, 220, 0)
            cv2.drawMarker(crop, local, color, cv2.MARKER_CROSS, 17, 2)
            crop = cv2.resize(crop, None, fx=2., fy=2., interpolation=cv2.INTER_NEAREST)
            panel = cv2.copyMakeBorder(
                crop, 28, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(panel, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (0, 0, 0), 1, cv2.LINE_AA)
            panels.append(panel)
        panel_height = max(panel.shape[0] for panel in panels)
        padded = []
        for panel in panels:
            padded.append(cv2.copyMakeBorder(
                panel, 0, panel_height-panel.shape[0], 0, 0,
                cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        montage = cv2.hconcat(padded)
        caption = (
            f"Holdout outlier {ordinal}; residual={outlier['reprojection_residual_px']:.3f}px; "
            f"descriptor={outlier['descriptor_distance']:.1f}; "
            f"ratio F/R={outlier['forward_ratio']:.3f}/{outlier['reverse_ratio']:.3f}"
        )
        caption_image = np.full((30, montage.shape[1], 3), 255, dtype=np.uint8)
        cv2.putText(caption_image, caption, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 0, 0), 1, cv2.LINE_AA)
        montage = cv2.vconcat([caption_image, montage])
        _write_image(OUTPUT / "outlier_crops" / f"outlier_{ordinal:02}.png", montage)


def _synthetic_split_feasibility(case, config):
    import floorplan_change.registration as registration
    from floorplan_change.roi import roi_mask

    reference = case["reference"]
    target = case["target"]
    if reference.shape == target.shape and np.array_equal(reference, target):
        return {"status": "not_applicable_exact_identity"}
    roi = roi_mask(target.shape, config.roi, config.roi_polygon) > 0
    reference_points, reference_descriptors, reference_scale = registration._features(reference)
    target_points, target_descriptors, target_scale = registration._features(
        target, np.uint8(roi) * 255)
    if reference_descriptors is None or target_descriptors is None:
        return {"status": "insufficient_features", "mutual_ratio_match_count": 0}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(reference_descriptors, target_descriptors, k=2)
    reverse = matcher.knnMatch(target_descriptors, reference_descriptors, k=2)
    reverse_good = {
        (group[0].trainIdx, group[0].queryIdx)
        for group in reverse
        if len(group) == 2 and group[0].distance < .75 * group[1].distance
    }
    matches = [
        group[0] for group in forward
        if len(group) == 2 and group[0].distance < .75 * group[1].distance
        and (group[0].queryIdx, group[0].trainIdx) in reverse_good
    ]
    source = np.asarray([
        reference_points[match.queryIdx].pt for match in matches
    ], dtype=np.float64).reshape(-1, 2) / reference_scale
    destination = np.asarray([
        target_points[match.trainIdx].pt for match in matches
    ], dtype=np.float64).reshape(-1, 2) / target_scale
    source_radii = np.asarray([
        reference_points[match.queryIdx].size / (2. * reference_scale)
        for match in matches
    ], dtype=np.float64)
    target_radii = np.asarray([
        target_points[match.trainIdx].size / (2. * target_scale)
        for match in matches
    ], dtype=np.float64)
    random_holdout = registration._validation_indices(
        len(matches), config.registration_min_validation_points)
    splits = _spatial_holdout_splits(
        source, destination, source_radii, target_radii, roi, random_holdout,
        config.registration_min_validation_points)
    result = {"status": "measured", "mutual_ratio_match_count": len(matches)}
    for candidate, key in (
        ("random", "random"),
        ("spatial_group", "spatial_group"),
        ("spatial_block", "spatial_block"),
    ):
        split = splits["splits"][key]
        result[candidate] = {
            "fit_candidate_count": int(len(split["fit"])),
            "holdout_count": int(len(split["holdout"])),
            "buffered_excluded_count": int(len(split["buffered"])),
            "holdout_index_overlap": int(np.intersect1d(
                split["fit"], split["holdout"]).size),
            "support_group_overlap": int(len(np.intersect1d(
                np.unique(splits["component_labels"][split["fit"]]),
                np.unique(splits["component_labels"][split["holdout"]]),
            ))),
            "fit_holdout_feature_support_overlap_pairs": int(
                np.count_nonzero(splits["overlap"][
                    np.ix_(split["fit"], split["holdout"])])),
            "fit_holdout_reference_support_overlap_pairs": int(np.count_nonzero(
                splits["reference_support_overlap"][
                    np.ix_(split["fit"], split["holdout"])])),
            "fit_holdout_target_support_overlap_pairs": int(np.count_nonzero(
                splits["target_support_overlap"][
                    np.ix_(split["fit"], split["holdout"])])),
            "split_available": bool(
                len(split["fit"]) >= 8 and
                len(split["holdout"]) >= config.registration_min_validation_points
            ),
        }
    result["support_group_analysis"] = splits["group_summary"]
    if "spatial_block" in splits["splits"]:
        result["spatial_block"]["selected_target_roi_cells"] = [
            int(cell) for cell in splits["selected_block_cells"]
        ]
    return result


def _score_masks(prediction, truth, evaluation_area):
    prediction = prediction & evaluation_area
    truth = truth & evaluation_area
    true_positive = int(np.count_nonzero(prediction & truth))
    false_positive = int(np.count_nonzero(prediction & ~truth))
    false_negative = int(np.count_nonzero(truth & ~prediction))
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else None
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else None
    )
    f1 = (
        2. * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall else None
    )
    return {
        "ground_truth_pixels": int(np.count_nonzero(truth)),
        "true_positive_pixels": true_positive,
        "false_positive_pixels": false_positive,
        "false_negative_pixels": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _run_synthetic_worker(generator_path):
    import runpy

    from floorplan_change import Config, run_pipeline
    from floorplan_change.difference import change_regions, difference_masks
    from floorplan_change.registration import AlignmentError

    generator_path = Path(generator_path).resolve()
    if not generator_path.is_file():
        raise FileNotFoundError("Synthetic generator not found: " + str(generator_path))
    generator = runpy.run_path(str(generator_path))
    cases = generator["synthetic_cases"]()
    old_results_path = Path(generator["OUTPUT"])
    with old_results_path.open(encoding="utf-8") as stream:
        old_results = json.load(stream)
    old_cases = {
        case["name"]: case for case in old_results.get("synthetic_cases", [])
    }
    results = []
    for case in cases:
        config = Config(roi=case["roi"])
        cv2.setRNGSeed(int(generator["SEED"]))
        try:
            result = run_pipeline(case["reference"], case["target"], config=config)
        except AlignmentError as error:
            results.append({
                "name": case["name"],
                "pipeline_status": "FAILED",
                "failure_message": str(error),
                "reason_codes": list(error.reason_codes),
                "spatial_split_feasibility": _synthetic_split_feasibility(case, config),
            })
            continue

        reference = case["reference"]
        target = case["target"]
        requested = result["subject_roi_mask"] > 0
        comparable = result["comparison_mask"] > 0
        truth = (
            np.any(target != case["ideal_target"], axis=2)
            if case.get("ideal_target") is not None else
            np.zeros(target.shape[:2], dtype=bool)
        )
        raw_added, raw_removed = difference_masks(
            result["aligned_reference"], target,
            result["comparison_mask"], config)
        regions, kept_added, kept_removed, suppressed = change_regions(
            raw_added, raw_removed, result["comparison_mask"], config)
        pipeline_added = result["added_mask"] > 0
        pipeline_removed = result["removed_mask"] > 0
        matrix = np.asarray(result["alignment"]["matrix"], dtype=np.float64)
        transform_metrics = generator["evaluate_transform"](
            matrix, case["truth_center"], reference.shape, target.shape)
        old_case = old_cases.get(case["name"], {})
        old_orb = old_case.get("methods", {}).get("production_orb_ransac", {})
        old_errors = old_orb.get("known_transform_errors", {})
        results.append({
            "name": case["name"],
            "tags": list(case.get("tags", [])),
            "pipeline_status": result["alignment_result"].status,
            "validation_status": result["alignment_result"].validation_status,
            "reliability_source": result["alignment_result"].reliability_source,
            "comparison_coverage": float(result["alignment"].get("comparison_coverage", 0.)),
            "matrix_reference_to_target_pixel_center": matrix.tolist(),
            "max_corner_error_px": transform_metrics["max_corner_error_px"],
            "historical_additional_probe_max_corner_error_px":
                old_errors.get("max_corner_error_px"),
            "independent_validation_residual": transform_metrics[
                "independent_validation_residual"],
            "raw_changed_pixels": result["manifest"]["raw_changed_pixels"],
            "retained_changed_pixels": result["manifest"]["changed_pixels"],
            "change_regions": result["manifest"]["change_count"],
            "suppressed_regions": result["manifest"]["suppressed_regions"],
            "replayed_difference_matches_pipeline": bool(
                np.array_equal(kept_added, pipeline_added) and
                np.array_equal(kept_removed, pipeline_removed) and
                len(regions) == result["manifest"]["change_count"] and
                len(suppressed) == result["manifest"]["suppressed_regions"]
            ),
            "ground_truth_pixels_in_requested_roi": int(np.count_nonzero(truth & requested)),
            "ground_truth_pixels_in_comparable_area": int(np.count_nonzero(
                truth & comparable)),
            "raw_change_preservation_requested_roi": _score_masks(
                raw_added | raw_removed, truth, requested),
            "raw_change_preservation_comparable_area": _score_masks(
                raw_added | raw_removed, truth, comparable),
            "retained_change_preservation_requested_roi": _score_masks(
                pipeline_added | pipeline_removed, truth, requested),
            "retained_change_preservation_comparable_area": _score_masks(
                pipeline_added | pipeline_removed, truth, comparable),
            "spatial_split_feasibility": _synthetic_split_feasibility(case, config),
        })

    output = {
        "generator_path": str(generator_path),
        "generator_sha256": _hash_bytes(generator_path.read_bytes()),
        "historical_results_path": str(old_results_path),
        "historical_results_sha256": _hash_bytes(old_results_path.read_bytes()),
        "historical_results_preserved": True,
        "case_count": len(cases),
        "pipeline_success_count": sum(
            item["pipeline_status"] != "FAILED" for item in results),
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": int(cv2.getNumThreads()),
        },
        "results": results,
    }
    output_path = OUTPUT / "synthetic_12_pipeline_replay.json"
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    print(json.dumps({
        "case_count": output["case_count"],
        "pipeline_success_count": output["pipeline_success_count"],
        "output": str(output_path),
        "historical_results_preserved": output["historical_results_preserved"],
    }, ensure_ascii=False, indent=2))


def _signature(record):
    return {
        "stage_hashes": record["stage_hashes"],
        "counts": record["counts"],
        "alignment_status": record["alignment_status"],
        "validation_status": record["validation_status"],
        "reliability_source": record["reliability_source"],
        "ecc_accepted": record["ecc"]["accepted"],
    }


def _main():
    explicit_seed = None
    requested_threads = None
    if "--synthetic-worker" in sys.argv:
        index = sys.argv.index("--synthetic-worker")
        _run_synthetic_worker(sys.argv[index + 1])
        return
    if "--threads" in sys.argv:
        index = sys.argv.index("--threads")
        requested_threads = int(sys.argv[index + 1])
        cv2.setNumThreads(requested_threads)
    if "--rng-seed" in sys.argv:
        index = sys.argv.index("--rng-seed")
        explicit_seed = int(sys.argv[index + 1])
        cv2.setRNGSeed(explicit_seed)

    if "--worker" in sys.argv:
        reference, target, config, _ = _load_inputs()
        record, _ = _run_once(reference, target, config)
        record["process_controls"] = {
            "explicit_opencv_rng_seed": explicit_seed,
            "requested_opencv_threads": requested_threads,
        }
        print(json.dumps(record, ensure_ascii=True, separators=(",", ":")))
        return

    reference, target, config, prior = _load_inputs()
    same_process = []
    first_detail = None
    for index in range(10):
        record, detail = _run_once(
            reference, target, config, include_outliers=(index == 0))
        record["run_id"] = f"same_process_{index + 1:02}"
        same_process.append(record)
        if first_detail is None:
            first_detail = detail

    subprocess_runs = []
    for index in range(5):
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            cwd=str(ROOT), check=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        json_start = completed.stdout.find("{")
        if json_start < 0:
            raise RuntimeError("Independent worker did not emit JSON: " + completed.stderr)
        record = json.loads(completed.stdout[json_start:])
        record["run_id"] = f"independent_process_{index + 1:02}"
        record["stderr"] = completed.stderr.strip()
        subprocess_runs.append(record)

    controlled_contexts = []
    for label, flags in (
        ("threads_1", ["--threads", "1"]),
        ("rng_seed_270119", ["--rng-seed", "270119"]),
        ("threads_1_rng_seed_270119", ["--threads", "1", "--rng-seed", "270119"]),
    ):
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", *flags],
            cwd=str(ROOT), check=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        json_start = completed.stdout.find("{")
        if json_start < 0:
            raise RuntimeError("Controlled worker did not emit JSON: " + completed.stderr)
        controlled_record = json.loads(completed.stdout[json_start:])
        baseline_hashes = same_process[0]["stage_hashes"]
        differences = [
            stage for stage, digest in controlled_record["stage_hashes"].items()
            if digest != baseline_hashes[stage]
        ]
        controlled_contexts.append({
            "context": label,
            "process_controls": controlled_record["process_controls"],
            "environment": controlled_record["environment"],
            "counts": controlled_record["counts"],
            "matrix_pixel_edge_r2t": controlled_record["matrix_pixel_edge_r2t"],
            "different_stages_from_baseline": differences,
            "stage_hashes_equal_to_baseline": not differences,
        })

    records = same_process + subprocess_runs
    stage_names = list(records[0]["stage_hashes"])
    stage_unique_counts = {
        stage: len({record["stage_hashes"][stage] for record in records})
        for stage in stage_names
    }
    first_divergent_stage = next(
        (stage for stage in stage_names if stage_unique_counts[stage] > 1), None)
    signatures = [_signature(record) for record in records]
    same_signature = all(item == signatures[0] for item in signatures[1:])
    spatial_holdout_comparison = _spatial_holdout_comparison(
        first_detail, same_process[0], config)
    report = {
        "inputs": {
            "reference_file": REFERENCE_NAME,
            "target_file": TARGET_NAME,
            "page": 4,
            "render_scale": 2.0,
            "reference_pdf_sha256": reference.source_sha256,
            "target_pdf_sha256": target.source_sha256,
            "reference_render_sha256": _hash_array(reference.image),
            "target_render_sha256": _hash_array(target.image),
            "roi_file": str(ROI_PATH.relative_to(ROOT)),
            "roi_pixels": int(first_detail["roi"].sum()),
            "prior_manifest_reference_render_matches":
                _hash_array(reference.image) == prior["ref_sha256"],
            "prior_manifest_target_render_matches":
                _hash_array(target.image) == prior["target_sha256"],
            "config": config.__dict__,
        },
        "environment": same_process[0]["environment"],
        "run_counts": {"same_process": len(same_process), "independent_process": len(subprocess_runs)},
        "all_deterministic_signatures_equal": same_signature,
        "unique_hashes_by_stage": stage_unique_counts,
        "first_divergent_stage": first_divergent_stage,
        "same_process_runs": same_process,
        "independent_process_runs": subprocess_runs,
        "controlled_contexts": controlled_contexts,
        "spatial_holdout_comparison": spatial_holdout_comparison,
        "outlier_analysis": first_detail["outliers"],
        "prior_saved_manifest_metrics": {
            key: prior.get(key) for key in ("change_count", "raw_changed_pixels",
                                             "changed_pixels", "suppressed_regions")
        },
    }
    _write_visual_diagnostics(first_detail)
    (OUTPUT / "run_diagnostics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    (OUTPUT / "outlier_analysis.json").write_text(
        json.dumps(report["outlier_analysis"], ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    (OUTPUT / "spatial_holdout_comparison.json").write_text(
        json.dumps(spatial_holdout_comparison, ensure_ascii=False, indent=2,
                   allow_nan=False),
        encoding="utf-8")
    print(json.dumps({
        "all_deterministic_signatures_equal": same_signature,
        "unique_hashes_by_stage": stage_unique_counts,
        "first_divergent_stage": first_divergent_stage,
        "runs": len(records),
        "outliers": len(report["outlier_analysis"]),
        "spatial_holdout_candidates": {
            key: value.get("validation_status")
            for key, value in spatial_holdout_comparison.items()
            if isinstance(value, dict) and "validation_status" in value
        },
        "controlled_contexts": controlled_contexts,
        "output": str(OUTPUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
