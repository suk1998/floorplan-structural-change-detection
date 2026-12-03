"""Shared-content alignment followed by direct, tolerant image comparison."""
from dataclasses import asdict
import hashlib
import numpy as np
from .config import Config
from .contracts import AlignmentResult, CoordinateFrame, CoordinateTransform, DrawingFrame
from .coordinates import invert_transform, opencv_center_to_edge_transform
from .registration import AlignmentError, align_reference_result
from .difference import difference_masks, change_regions
from .non_structural import classify_change_regions, category_masks
from .comparison_report import describe, render, export
from .roi import comparison_roi, preview_roi, roi_mask


def run_pipeline(ref_image, target_image, output_dir=None, config=None, ground_truth=None,
                 evaluation_threshold=.3):
    """Compare uint8 BGR images. All output coordinates belong to original Target.

    ground_truth, when supplied, contains normalized [x1, y1, x2, y2] boxes.
    Use evaluation.load_ground_truth / normalize_ground_truth for external xywh JSON.
    """
    cfg = config or Config()
    frames = None
    if isinstance(ref_image, DrawingFrame) or isinstance(target_image, DrawingFrame):
        if not isinstance(ref_image, DrawingFrame) or not isinstance(target_image, DrawingFrame):
            raise ValueError("두 입력은 모두 DrawingFrame이거나 모두 이미지여야 합니다.")
        if ref_image.role != "REFERENCE" or target_image.role != "TARGET":
            raise ValueError("프레임은 REFERENCE, TARGET 순서로 전달해야 합니다.")
        frames = (ref_image, target_image)
        ref_image, target_image = ref_image.image, target_image.image
    for image in (ref_image, target_image):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16):
            raise ValueError("입력은 16×16 이상 uint8 BGR 이미지여야 합니다.")
    if frames is not None:
        reference_frame, target_frame = frames
        if ((reference_frame.height, reference_frame.width) != ref_image.shape[:2] or
                (target_frame.height, target_frame.width) != target_image.shape[:2]):
            raise ValueError("프레임 크기가 실제 이미지와 일치하지 않습니다.")
        reference_coordinate = reference_frame.native_coordinate
        target_coordinate = target_frame.native_coordinate
    else:
        reference_frame_id = "array:REFERENCE:" + hashlib.sha256(ref_image.tobytes()).hexdigest()
        target_frame_id = "array:TARGET:" + hashlib.sha256(target_image.tobytes()).hexdigest()
        reference_coordinate = CoordinateFrame(
            reference_frame_id + ":native", reference_frame_id, "NATIVE",
            ref_image.shape[1], ref_image.shape[0], "PIXEL", "PIXEL_EDGE")
        target_coordinate = CoordinateFrame(
            target_frame_id + ":native", target_frame_id, "NATIVE",
            target_image.shape[1], target_image.shape[0], "PIXEL", "PIXEL_EDGE")

    try:
        reference, support, reliable, requested, alignment = align_reference_result(
            ref_image, target_image, cfg)
    except AlignmentError as exc:
        requested = roi_mask(target_image.shape, cfg.roi, cfg.roi_polygon) > 0
        empty = np.zeros(target_image.shape[:2], dtype=bool)
        failure = AlignmentResult(
            reference_coordinate.frame_id, target_coordinate.frame_id,
            target_coordinate.coordinate_id, None, None,
            "ORB_RANSAC_similarity" if cfg.registration else "user_aligned",
            "NO_RELIABLE_TRANSFORM", "FAILED", "FAILED",
            exc.diagnostics.get("fitting_metrics", {}),
            exc.diagnostics.get("independent_validation_metrics", {}),
            requested, empty, empty, empty, requested, 0., None, target_image,
            exc.reason_codes or ("ALIGNMENT_FAILED",))
        exc.alignment_result = failure
        exc.diagnostics["alignment_result"] = failure.metadata()
        raise
    r2t = CoordinateTransform(
        reference_coordinate.frame_id + ":to:" + target_coordinate.frame_id,
        reference_coordinate, target_coordinate,
        opencv_center_to_edge_transform(alignment["matrix"]), "baseline_opencv_ref_to_target")
    t2r = invert_transform(r2t)
    comparable = (support > 0) & (reliable > 0) & (requested > 0)
    requested_bool = requested > 0
    support_bool = support > 0
    reliable_bool = reliable > 0
    uncompared_bool = requested_bool & ~comparable
    status = alignment["alignment_status"]
    alignment_result = AlignmentResult(
        reference_coordinate.frame_id, target_coordinate.frame_id,
        target_coordinate.coordinate_id, r2t, t2r,
        alignment["method"], alignment["reliability_source"],
        status, alignment["validation_status"],
        alignment["fitting_metrics"], alignment["independent_validation_metrics"],
        requested_bool, support_bool, reliable_bool, comparable, uncompared_bool,
        float(np.count_nonzero(comparable) / np.count_nonzero(requested_bool)),
        reference, target_image, tuple(alignment["reason_codes"]))
    valid = np.uint8(alignment_result.comparable_mask) * 255
    alignment["coordinate_contract"] = {
        "comparison_coordinate_id": target_coordinate.coordinate_id,
        "mask_coordinate_id": target_coordinate.coordinate_id,
        "matrix_convention": "PIXEL_EDGE",
        "matrix_r2t": r2t.matrix.tolist(), "matrix_t2r": t2r.matrix.tolist(),
        "source_coordinate_id": r2t.source_coordinate_id,
        "destination_coordinate_id": r2t.destination_coordinate_id,
        "mathematical_validity_is_not_alignment_reliability": True,
    }
    alignment["alignment_result"] = alignment_result.metadata()
    added, removed = difference_masks(
        alignment_result.aligned_reference, alignment_result.target_image, valid, cfg)
    raw_count = int(np.count_nonzero(added | removed))
    changes, added, removed, suppressed = change_regions(added, removed, valid, cfg)
    structural, non_structural, review = classify_change_regions(changes, added, removed)
    classified_by_id = {region["change_id"]: region
                        for region in structural + non_structural + review}
    changes = [classified_by_id[region["change_id"]] for region in changes]
    category_mask = category_masks(changes, added, removed)
    rows = describe(changes, target_image.shape)
    structural_rows = describe(structural, target_image.shape)
    review_rows = describe(review, target_image.shape)
    overlay, numbered = render(target_image, added, removed, changes, valid)
    structural_overlay, structural_numbered = render(
        target_image, added & category_mask["STRUCTURAL_CANDIDATE"],
        removed & category_mask["STRUCTURAL_CANDIDATE"], structural, valid)
    result = {
        "aligned_reference": alignment_result.aligned_reference, "target_result": overlay,
        "target_numbered_result": numbered, "alignment": alignment,
        "alignment_result": alignment_result,
        "structural_target_result": structural_overlay,
        "structural_target_numbered_result": structural_numbered,
        "subject_roi_mask": requested, "roi_preview": preview_roi(target_image, requested),
        "comparison_mask": valid, "uncompared_mask": np.uint8((requested > 0) & (valid == 0))*255,
        "support_mask": support, "reliable_mask": reliable,
        "added_mask": np.uint8(added)*255, "removed_mask": np.uint8(removed)*255,
        "changes": changes, "rows": rows, "all_change_regions": changes,
        "structural_rows": structural_rows, "review_rows": review_rows,
        "structural_candidates": structural,
        "non_structural_regions": non_structural,
        "review_regions": review,
        "classification_masks": {key: np.uint8(value) * 255 for key, value in category_mask.items()},
        "rejected_candidates": suppressed,
        "manifest": {
            "architecture": "aligned-image-difference-v1",
            "core_definition": "same_structure_inside_building_roi_then_detect_deviation",
            "coordinate_system": "original_target", "bbox_format": "xyxy_exclusive",
            "subject_roi_required": True,
            "ref_role": "immutable_baseline",
            "target_role": "final_render_canvas",
            "render_policy": "original_target_plus_change_markers",
            "ref_display_policy": "debug_only",
            "preserves_target_shape": list(target_image.shape),
            "config": asdict(cfg), "alignment": alignment,
            "ref_shape": list(ref_image.shape), "target_shape": list(target_image.shape),
            "ref_sha256": hashlib.sha256(ref_image.tobytes()).hexdigest(),
            "target_sha256": hashlib.sha256(target_image.tobytes()).hexdigest(),
            "change_count": len(changes), "raw_changed_pixels": raw_count,
            "changed_pixels": int(np.count_nonzero(added | removed)),
            "added_pixels": int(added.sum()), "removed_pixels": int(removed.sum()),
            "suppressed_regions": len(suppressed), "evaluation_enabled": ground_truth is not None,
            "limitations": [
                "Visual ink differences, including text and symbols; no wall/door or movement classification",
                "Differences within pixel/color tolerances and regions below minimum area are ignored",
                "Only the overlapping requested area is compared; unobserved content is not a deletion",
                "Registration fits a single similarity transform; no local or perspective deformation",
            ],
        },
    }
    if frames is not None:
        requested_roi = comparison_roi(target_frame.frame_id, requested, cfg.roi, cfg.roi_polygon)
        result["coordinate_transforms"] = {"reference_to_target": r2t, "target_to_reference": t2r}
        result["reference_frame"] = reference_frame
        result["target_frame"] = target_frame
        result["requested_roi"] = requested_roi
        result["manifest"]["reference_frame"] = reference_frame.metadata()
        result["manifest"]["target_frame"] = target_frame.metadata()
        result["manifest"]["requested_roi"] = {
            "roi_id": requested_roi.roi_id, "frame_id": requested_roi.frame_id,
            "coordinate_id": requested_roi.coordinate_id,
            "mode": requested_roi.mode, "polygon": requested_roi.polygon,
            "polygon_coordinates": "normalized_target",
            "polygon_convention": requested_roi.polygon_convention,
            "polygon_coordinate_id": requested_roi.polygon_coordinate_id,
            "mask": "subject_roi_mask",
        }
    else:
        result["coordinate_transforms"] = {"reference_to_target": r2t, "target_to_reference": t2r}
    if ground_truth is not None:
        from .evaluation import build_evaluation_artifacts, evaluation_overlay, scope_ground_truth
        scoped_truth, ignored, partial = scope_ground_truth(ground_truth, valid)
        evaluation_result = {**result, "changes": structural,
                     "review_candidates": review,
                     "rejected_candidates": non_structural + suppressed}
        result["evaluation"] = build_evaluation_artifacts(evaluation_result, scoped_truth, evaluation_threshold)
        result["evaluation"]["metrics"].update(outside_comparison_gt_ids=ignored, partial_comparison_gt_ids=partial)
        result["evaluation"]["overlay"], _ = evaluation_overlay(target_image, result, scoped_truth, evaluation_threshold)
        result["evaluation"]["overlay"][valid == 0] = target_image[valid == 0]
    if output_dir is not None:
        export(output_dir, result)
    return result
