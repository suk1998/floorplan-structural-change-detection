"""Reproduce Raster/LSD baselines and compare independent contour regions."""
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from floorplan_change.config import Config
from floorplan_change.lsd_change import LSDSettings, run_lsd_comparison
from floorplan_change.pipeline import run_pipeline
from floorplan_change.region_geometry import GeometrySettings, run_geometry_comparison
from floorplan_change.ui.pdf_loader import load_frame
from floorplan_change.coordinates import transform_points

DIAGNOSTICS_PATH = (
    ROOT / "comparison_validation" / "stage05_final_stabilization"
    / "run_diagnostics.json"
)
LSD_EVIDENCE_PATH = (
    ROOT / "comparison_validation" / "stage06_lsd" / "lsd_evidence.json"
)
REFERENCE_PATH = ROOT / "source_drawings" / "\uC790\uC774\uC0AC\uC5C5\uC2B9\uC778\uB3C4\uC11C.pdf"
TARGET_PATH = ROOT / "source_drawings" / "\uC790\uC774\uC2E4\uC2DC\uB3C4\uC11C.pdf"
EXPECTED_RASTER_COUNTS = {
    "change_regions": 114,
    "raw_changed_pixels": 22519,
    "retained_changed_pixels": 21651,
    "suppressed_regions": 267,
}
EXPECTED_LSD_COUNTS = {
    "reference_observations": 1840,
    "target_observations": 1752,
    "associations": 1133,
    "candidates": 606,
}
GEOMETRY_COLORS = {
    "raster": (0, 0, 255),
    "lsd": (255, 0, 255),
    "geometry": (0, 165, 255),
    "common": (0, 220, 0),
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _array_hash(array):
    return _sha256(np.ascontiguousarray(array).tobytes())


def _save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def _draw_region_observations(image, observations, path):
    canvas = image.copy()
    for observation in observations:
        for ring in observation["outer_rings_native_edge"]:
            points = np.rint(np.asarray(ring) - .5).astype(np.int32)
            if len(points) >= 3:
                cv2.polylines(canvas, [points], True, (0, 220, 255), 1, cv2.LINE_AA)
        for ring in observation["hole_rings_native_edge"]:
            points = np.rint(np.asarray(ring) - .5).astype(np.int32)
            if len(points) >= 3:
                cv2.polylines(canvas, [points], True, (255, 180, 0), 1, cv2.LINE_AA)
    _save_image(path, canvas)


def _draw_geometry_changes(target, added, removed, path):
    overlay = target.copy()
    for mask, color in ((added, GEOMETRY_COLORS["geometry"]),
                        (removed, (255, 255, 0))):
        if np.any(mask):
            tinted = np.empty_like(overlay)
            tinted[:] = color
            overlay[mask] = cv2.addWeighted(
                target[mask], .35, tinted[mask], .65, 0.)
            contours, _ = cv2.findContours(
                np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 1, cv2.LINE_AA)
    _save_image(path, overlay)


def _draw_lsd_mask(shape, candidates, coverage):
    mask = np.zeros(shape[:2], dtype=bool)
    for candidate in candidates:
        for geometry in candidate.get("geometry_target_native", []):
            points = np.rint(geometry["points_target_edge"]).astype(np.int32)
            cv2.line(mask.view(np.uint8), tuple(points[0]), tuple(points[1]), 1, 3)
    return mask & coverage


def _pair_partition(left, right):
    return {
        "left_only": left & ~right,
        "right_only": right & ~left,
        "common": left & right,
        "union": left | right,
    }


def _pair_visual(target, partition, left_name, right_name, path):
    color = np.zeros_like(target)
    color[partition["left_only"]] = GEOMETRY_COLORS[left_name]
    color[partition["right_only"]] = GEOMETRY_COLORS[right_name]
    color[partition["common"]] = GEOMETRY_COLORS["common"]
    visual = cv2.addWeighted(target, .55, color, .9, 0.)
    _save_image(path, visual)


def _triple_visual(target, raster, lsd, geometry, path):
    color = np.zeros_like(target)
    color[raster & ~lsd & ~geometry] = GEOMETRY_COLORS["raster"]
    color[lsd & ~raster & ~geometry] = GEOMETRY_COLORS["lsd"]
    color[geometry & ~raster & ~lsd] = GEOMETRY_COLORS["geometry"]
    color[raster & lsd & ~geometry] = (255, 255, 0)
    color[raster & geometry & ~lsd] = (0, 165, 255)
    color[lsd & geometry & ~raster] = (0, 255, 0)
    color[raster & lsd & geometry] = (255, 255, 255)
    _save_image(path, cv2.addWeighted(target, .5, color, .9, 0.))


def _save_crop_pairs(reference, target, exclusive_mask, added_labels, removed_labels,
                     candidates, inverse_transform, out_dir, limit=12):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(exclusive_mask), connectivity=8)
    regions = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area:
            regions.append((area, y, x, width, height, label))
    regions.sort(key=lambda item: (-item[0], item[1], item[2]))
    candidate_lookup = {
        (candidate["relation_hypothesis"], candidate["region_label"]):
            candidate["candidate_id"]
        for candidate in candidates
    }
    index = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for rank, (area, y, x, width, height, label) in enumerate(regions[:limit], 1):
        x1, y1 = max(0, x - 24), max(0, y - 24)
        x2, y2 = min(target.shape[1], x + width + 24), min(target.shape[0], y + height + 24)
        target_crop = target[y1:y2, x1:x2].copy()
        target_box = np.asarray([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        reference_box = transform_points(
            target_box, inverse_transform,
            source=inverse_transform.source, destination=inverse_transform.destination)
        rx1 = max(0, int(np.floor(reference_box[:, 0].min())) - 2)
        ry1 = max(0, int(np.floor(reference_box[:, 1].min())) - 2)
        rx2 = min(reference.shape[1], int(np.ceil(reference_box[:, 0].max())) + 2)
        ry2 = min(reference.shape[0], int(np.ceil(reference_box[:, 1].max())) + 2)
        reference_crop = reference[ry1:ry2, rx1:rx2].copy()
        height_out = max(target_crop.shape[0], reference_crop.shape[0])

        def resize_to_height(crop):
            width_out = max(1, round(crop.shape[1] * height_out / crop.shape[0]))
            return cv2.resize(crop, (width_out, height_out), interpolation=cv2.INTER_AREA)

        left, right = resize_to_height(reference_crop), resize_to_height(target_crop)
        header = np.full((28, left.shape[1] + right.shape[1], 3), 255, dtype=np.uint8)
        cv2.putText(header, "Reference native crop", (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(header, "Target native crop", (left.shape[1] + 6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
        image = np.vstack((header, np.hstack((left, right))))
        file_name = f"geometry_exclusive_{rank:02d}.png"
        _save_image(out_dir / file_name, image)

        crop_mask = labels[y1:y2, x1:x2] == label
        added_ids = np.unique(added_labels[y1:y2, x1:x2][crop_mask])
        removed_ids = np.unique(removed_labels[y1:y2, x1:x2][crop_mask])
        candidate_ids = []
        candidate_ids.extend(
            candidate_lookup.get(("ADDED_GEOMETRY_REGION", int(value)))
            for value in added_ids if value)
        candidate_ids.extend(
            candidate_lookup.get(("REMOVED_GEOMETRY_REGION", int(value)))
            for value in removed_ids if value)
        index.append({
            "rank_by_exclusive_pixel_area": rank,
            "file": file_name,
            "geometry_exclusive_pixels": area,
            "target_bbox_xyxy_edge": [x1, y1, x2, y2],
            "reference_crop_bbox_xyxy_edge": [rx1, ry1, rx2, ry2],
            "geometry_candidate_ids": sorted(set(
                item for item in candidate_ids if item)),
            "interpretation": "Spatially exclusive crop only; not a GT-confirmed change.",
        })
    return index


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
    prior_lsd = json.loads(LSD_EVIDENCE_PATH.read_text(encoding="utf-8"))["report"]
    reference = load_frame(REFERENCE_PATH, "REFERENCE", page=4, zoom=2.)
    target = load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.)
    inputs = diagnostics["inputs"]
    actual_pdf_hashes = {
        "reference": _sha256(REFERENCE_PATH.read_bytes()),
        "target": _sha256(TARGET_PATH.read_bytes()),
    }
    expected_pdf_hashes = {
        "reference": inputs["reference_pdf_sha256"],
        "target": inputs["target_pdf_sha256"],
    }
    if actual_pdf_hashes != expected_pdf_hashes:
        raise RuntimeError(f"PDF source hash mismatch: {actual_pdf_hashes}")
    actual_render_hashes = {
        "reference": _array_hash(reference.image),
        "target": _array_hash(target.image),
    }
    expected_render_hashes = {
        "reference": inputs["reference_render_sha256"],
        "target": inputs["target_render_sha256"],
    }
    if actual_render_hashes != expected_render_hashes:
        raise RuntimeError(f"Rendered image hash mismatch: {actual_render_hashes}")

    config = Config(**inputs["config"])
    raster_started = time.perf_counter()
    raster = run_pipeline(reference, target, config=config)
    raster_seconds = time.perf_counter() - raster_started
    raster_counts = {
        "change_regions": len(raster["changes"]),
        "raw_changed_pixels": int(raster["manifest"]["raw_changed_pixels"]),
        "retained_changed_pixels": int(
            np.count_nonzero(raster["added_mask"] | raster["removed_mask"])),
        "suppressed_regions": len(raster["rejected_candidates"]),
    }
    if raster_counts != EXPECTED_RASTER_COUNTS:
        raise RuntimeError(
            f"Stage 05 Raster baseline mismatch: {raster_counts}; "
            f"expected {EXPECTED_RASTER_COUNTS}")

    lsd_started = time.perf_counter()
    lsd = run_lsd_comparison(
        reference, target, raster["alignment_result"], LSDSettings())
    lsd_seconds = time.perf_counter() - lsd_started
    lsd_counts = {
        "reference_observations": len(lsd["reference_observations"]),
        "target_observations": len(lsd["target_observations"]),
        "associations": len(lsd["associations"]),
        "candidates": len(lsd["candidates"]),
    }
    prior_ids = sorted(
        item["candidate_id"] for item in prior_lsd["candidate_evidence"])
    current_ids = sorted(item["candidate_id"] for item in lsd["candidates"])
    if lsd_counts != EXPECTED_LSD_COUNTS or current_ids != prior_ids:
        raise RuntimeError(
            "Task 03 LSD baseline changed; refusing three-path comparison: "
            f"{lsd_counts}")

    geometry_started = time.perf_counter()
    geometry = run_geometry_comparison(
        reference, target, raster["alignment_result"], GeometrySettings())
    geometry_seconds = time.perf_counter() - geometry_started

    requested = np.asarray(raster["subject_roi_mask"], dtype=bool)
    raster_mask = (
        raster["added_mask"].astype(bool) |
        raster["removed_mask"].astype(bool)) & requested
    lsd_mask = _draw_lsd_mask(
        target.image.shape, lsd["candidates"], geometry["coverage_mask"])
    geometry_mask = geometry["added_mask"] | geometry["removed_mask"]
    pairwise = {
        "raster_geometry": _pair_partition(raster_mask, geometry_mask),
        "lsd_geometry": _pair_partition(lsd_mask, geometry_mask),
    }
    raster_geometry_path = OUTPUT / "raster_geometry_comparison.png"
    lsd_geometry_path = OUTPUT / "lsd_geometry_comparison.png"
    _pair_visual(
        target.image, pairwise["raster_geometry"], "raster", "geometry",
        raster_geometry_path)
    _pair_visual(
        target.image, pairwise["lsd_geometry"], "lsd", "geometry",
        lsd_geometry_path)
    _draw_region_observations(
        reference.image, geometry["reference_observations"],
        OUTPUT / "reference_geometry_observations.png")
    _draw_region_observations(
        target.image, geometry["target_observations"],
        OUTPUT / "target_geometry_observations.png")
    _draw_geometry_changes(
        target.image, geometry["added_mask"], geometry["removed_mask"],
        OUTPUT / "geometry_change_candidates.png")

    _save_image(
        OUTPUT / "raster_only_vs_geometry.png",
        _pair_partition_image(target.image, pairwise["raster_geometry"]["left_only"],
                              GEOMETRY_COLORS["raster"]))
    _save_image(
        OUTPUT / "geometry_only_vs_raster.png",
        _pair_partition_image(target.image, pairwise["raster_geometry"]["right_only"],
                              GEOMETRY_COLORS["geometry"]))
    _save_image(
        OUTPUT / "raster_geometry_common.png",
        _pair_partition_image(target.image, pairwise["raster_geometry"]["common"],
                              GEOMETRY_COLORS["common"]))
    _save_image(
        OUTPUT / "lsd_only_vs_geometry.png",
        _pair_partition_image(target.image, pairwise["lsd_geometry"]["left_only"],
                              GEOMETRY_COLORS["lsd"]))
    _save_image(
        OUTPUT / "geometry_only_vs_lsd.png",
        _pair_partition_image(target.image, pairwise["lsd_geometry"]["right_only"],
                              GEOMETRY_COLORS["geometry"]))
    _save_image(
        OUTPUT / "lsd_geometry_common.png",
        _pair_partition_image(target.image, pairwise["lsd_geometry"]["common"],
                              GEOMETRY_COLORS["common"]))

    geometry_exclusive = geometry_mask & ~raster_mask & ~lsd_mask
    _save_image(
        OUTPUT / "geometry_exclusive_both.png",
        _pair_partition_image(target.image, geometry_exclusive,
                              GEOMETRY_COLORS["geometry"]))
    union = raster_mask | lsd_mask | geometry_mask
    _triple_visual(
        target.image, raster_mask, lsd_mask, geometry_mask,
        OUTPUT / "raster_lsd_geometry_union.png")

    _save_image(OUTPUT / "raster_retained_mask.png", np.uint8(raster_mask) * 255)
    _save_image(OUTPUT / "lsd_candidate_line_mask.png", np.uint8(lsd_mask) * 255)
    _save_image(OUTPUT / "geometry_added_mask.png", np.uint8(geometry["added_mask"]) * 255)
    _save_image(OUTPUT / "geometry_removed_mask.png", np.uint8(geometry["removed_mask"]) * 255)

    crop_index = _save_crop_pairs(
        reference.image, target.image, geometry_exclusive,
        geometry["added_labels"], geometry["removed_labels"],
        geometry["candidates"],
        raster["alignment_result"].target_to_reference,
        OUTPUT / "geometry_exclusive_crops")
    (OUTPUT / "geometry_exclusive_crops" / "index.json").write_text(
        json.dumps(crop_index, ensure_ascii=False, indent=2), encoding="utf-8")

    pair_counts = {
        name: {key: int(np.count_nonzero(mask)) for key, mask in partition.items()}
        for name, partition in pairwise.items()
    }
    triple_counts = {
        "raster_only": int(np.count_nonzero(raster_mask & ~lsd_mask & ~geometry_mask)),
        "lsd_only": int(np.count_nonzero(lsd_mask & ~raster_mask & ~geometry_mask)),
        "geometry_only": int(np.count_nonzero(geometry_mask & ~raster_mask & ~lsd_mask)),
        "raster_lsd_common": int(np.count_nonzero(raster_mask & lsd_mask & ~geometry_mask)),
        "raster_geometry_common": int(np.count_nonzero(raster_mask & geometry_mask & ~lsd_mask)),
        "lsd_geometry_common": int(np.count_nonzero(lsd_mask & geometry_mask & ~raster_mask)),
        "all_common": int(np.count_nonzero(raster_mask & lsd_mask & geometry_mask)),
        "union": int(np.count_nonzero(union)),
    }
    candidates_by_type = {}
    for candidate in geometry["candidates"]:
        relation = candidate["relation_hypothesis"]
        candidates_by_type[relation] = candidates_by_type.get(relation, 0) + 1
    alignment = raster["alignment_result"]
    report = {
        "experiment": "Stage 06 Task 04 independent contour/region geometry comparison",
        "scope": "84A page 4, original PDFs, 2x render, existing manual ROI; isolated validation only",
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "opencv_opencl": bool(cv2.ocl.useOpenCL()),
        },
        "inputs": {
            "reference_path": str(REFERENCE_PATH.relative_to(ROOT)),
            "target_path": str(TARGET_PATH.relative_to(ROOT)),
            "page": 4,
            "render_scale": 2.0,
            "reference_pdf_sha256": actual_pdf_hashes["reference"],
            "target_pdf_sha256": actual_pdf_hashes["target"],
            "reference_render_sha256": actual_render_hashes["reference"],
            "target_render_sha256": actual_render_hashes["target"],
            "reference_shape": list(reference.image.shape),
            "target_shape": list(target.image.shape),
            "config": inputs["config"],
        },
        "stage05_raster": {
            "counts": raster_counts,
            "runtime_seconds": raster_seconds,
            "mask_sha256": _array_hash(np.uint8(raster_mask)),
            "alignment_status": alignment.status,
            "validation_status": alignment.validation_status,
            "coverage_ratio": alignment.coverage_ratio,
        },
        "task03_lsd": {
            "counts": lsd_counts,
            "candidate_relation_counts": prior_lsd["observation_counts"][
                "candidate_relation_counts"],
            "prior_run_id": prior_lsd["lsd_path_run"]["run_id"],
            "current_run_id": lsd["path_run"]["run_id"],
            "candidate_ids_match_prior_task03": current_ids == prior_ids,
            "runtime_seconds": lsd_seconds,
            "mask_sha256": _array_hash(np.uint8(lsd_mask)),
            "coverage": lsd["path_run"]["coverage"],
        },
        "geometry": {
            "settings": geometry["settings"],
            "path_run": geometry["path_run"],
            "candidate_relation_counts": candidates_by_type,
            "runtime_seconds": geometry_seconds,
            "added_mask_sha256": _array_hash(np.uint8(geometry["added_mask"])),
            "removed_mask_sha256": _array_hash(np.uint8(geometry["removed_mask"])),
            "exclusive_both_mask_pixels": int(np.count_nonzero(geometry_exclusive)),
            "exclusive_crop_count": len(crop_index),
        },
        "pairwise_pixel_set_diagnostics_only": pair_counts,
        "three_way_pixel_set_diagnostics_only": triple_counts,
        "candidate_event_set_operations": {
            "status": "NOT_EVALUATED",
            "reason": (
                "Raster regions, LSD line hypotheses and Geometry connected-region "
                "components have different granularity; existing 84A GT has no "
                "Native-frame event geometry. Pixel mask relations are diagnostic only."),
        },
        "evaluation": {
            "incremental_tp": None,
            "recall_gain": None,
            "fn_recovery_rate": None,
            "status": "NOT_EVALUATED",
            "reason": (
                "Existing 84A GT has no defensible Native-frame coordinate binding or "
                "declared completeness contract."),
        },
        "visualization_legend_bgr": {
            "raster_only": GEOMETRY_COLORS["raster"],
            "lsd_only": GEOMETRY_COLORS["lsd"],
            "geometry_only": GEOMETRY_COLORS["geometry"],
            "common": GEOMETRY_COLORS["common"],
            "removed_geometry_mask": [255, 255, 0],
            "triple_pairwise_intersections": {
                "raster_lsd": [255, 255, 0],
                "raster_geometry": [0, 165, 255],
                "lsd_geometry": [0, 255, 0],
                "all_three": [255, 255, 255],
            },
        },
        "crop_index": crop_index,
        "visualizations": [
            "reference_geometry_observations.png",
            "target_geometry_observations.png",
            "geometry_change_candidates.png",
            "raster_only_vs_geometry.png",
            "geometry_only_vs_raster.png",
            "lsd_only_vs_geometry.png",
            "geometry_only_vs_lsd.png",
            "raster_geometry_common.png",
            "lsd_geometry_common.png",
            "geometry_exclusive_both.png",
            "raster_lsd_geometry_union.png",
        ],
        "raster_regions": raster["changes"],
        "lsd_candidates": lsd["candidates"],
        "geometry_candidates": geometry["candidates"],
    }
    evidence = {
        "report": report,
        "reference_geometry_observations": geometry["reference_observations"],
        "target_geometry_observations": geometry["target_observations"],
        "projected_reference_geometry_observations":
            geometry["projected_reference_observations"],
    }
    (OUTPUT / "geometry_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT / "geometry_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "raster_counts": raster_counts,
        "lsd_counts": lsd_counts,
        "geometry_path_run": geometry["path_run"],
        "geometry_candidate_relation_counts": candidates_by_type,
        "pairwise_pixel_set_diagnostics_only": pair_counts,
        "three_way_pixel_set_diagnostics_only": triple_counts,
        "exclusive_crop_count": len(crop_index),
    }, ensure_ascii=False, indent=2))


def _pair_partition_image(target, mask, color):
    visual = target.copy()
    if np.any(mask):
        tint = np.empty_like(visual)
        tint[:] = color
        visual[mask] = cv2.addWeighted(
            target[mask], .35, tint[mask], .65, 0.)
    return visual


if __name__ == "__main__":
    main()
