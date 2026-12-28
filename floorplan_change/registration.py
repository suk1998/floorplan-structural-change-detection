"""Fit one global Ref -> Target transform to shared, spatially distributed content."""
from floorplan_change.performance import measured,stage

import cv2
import numpy as np
from .roi import roi_mask


class AlignmentError(ValueError):
    def __init__(self, message, reason_codes=(), diagnostics=None):
        super().__init__(message)
        self.status = "FAILED"
        self.reason_codes = tuple(reason_codes)
        self.diagnostics = diagnostics or {}


def _features(image, mask=None):
    scale = min(1., 1800 / max(image.shape[:2]))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if mask is not None:
        mask = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    points, descriptors = cv2.ORB_create(nfeatures=8000).detectAndCompute(small, mask)
    return points, descriptors, scale


def _error_metrics(errors):
    errors = np.asarray(errors, dtype=np.float64)
    if not len(errors):
        return {"count": 0, "median_px": None, "rmse_px": None,
                "p95_px": None, "max_px": None}
    return {
        "count": int(len(errors)),
        "median_px": float(np.median(errors)),
        "rmse_px": float(np.sqrt(np.mean(np.square(errors)))),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(np.max(errors)),
    }


def _spatial_metrics(points, roi):
    x, y, width, height = cv2.boundingRect(roi)
    points = np.asarray(points, dtype=np.float64)
    if not len(points):
        return {"coverage_xy": [0., 0.], "occupied_grid_cells": 0,
                "max_cell_fraction": 0.}
    extent = np.maximum([width - 1, height - 1], 1)
    coverage = np.ptp(points, axis=0) / extent
    cells = np.floor((points - [x, y]) / np.maximum([width, height], 1) * 4).astype(int)
    cells = np.clip(cells, 0, 3)
    _, counts = np.unique(cells[:, 1] * 4 + cells[:, 0], return_counts=True)
    return {
        "coverage_xy": [float(value) for value in coverage],
        "occupied_grid_cells": int(len(counts)),
        "max_cell_fraction": float(counts.max() / len(points)),
    }


def _validation_indices(match_count, minimum):
    count = match_count
    holdout_count = min(max(minimum, int(np.ceil(count * .2))), count - 8)
    if holdout_count < minimum:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.random.default_rng(270119).choice(
        count, size=holdout_count, replace=False).astype(np.int64))


def _point_errors(source, destination, matrix):
    predicted = source @ matrix[:2, :2].T + matrix[:2, 2]
    return np.linalg.norm(predicted - destination, axis=1)


def _refine(reference, target, matrix, roi, validation_source, validation_target,
            validation_threshold_px):
    """Small rigid ECC correction on unchanged content only.

    ECC returns template -> input; invert it before composing Ref -> Target.
    Ref: https://docs.opencv.org/4.0.0/dc/d6b/group__video__track.html
    Never deform local changed regions to make them look unchanged.
    """
    scale = min(1., 1200 / max(target.shape[:2]))
    size = (max(1, round(target.shape[1]*scale)), max(1, round(target.shape[0]*scale)))
    sx, sy = size[0]/target.shape[1], size[1]/target.shape[0]
    # OpenCV resize maps pixel centers, not the top-left corner of a pixel.
    scaling = np.array([[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]])
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    fixed = cv2.resize(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    full_size = (target.shape[1], target.shape[0])
    # Both views must use the same sampling. Direct warp-to-small with LINEAR
    # versus resize with AREA otherwise manufactures a subpixel displacement.
    initial = cv2.resize(cv2.warpAffine(gray, matrix[:2], full_size, borderValue=255),
                         size, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(cv2.warpAffine(np.full(reference.shape[:2], 255, np.uint8),
                       matrix[:2], full_size, borderValue=0), size, interpolation=cv2.INTER_AREA)
    valid = cv2.erode(np.uint8(valid == 255), np.ones((9, 9), np.uint8))
    valid &= cv2.resize(roi, size, interpolation=cv2.INTER_NEAREST) > 0
    a, b = np.uint8(initial < 200), np.uint8(fixed < 200)
    kernel = np.ones((5, 5), np.uint8)
    changed = (a & (cv2.dilate(b, kernel) == 0)) | (b & (cv2.dilate(a, kernel) == 0))
    stable = valid & (cv2.dilate(changed, np.ones((9, 9), np.uint8)) == 0)
    if np.count_nonzero(stable & a & b) < 100:
        return matrix, False, {
            "attempted": False, "reason": "insufficient_stable_pixels",
            "raw_candidate_matrix_center": None,
        }
    try:
        _, correction = cv2.findTransformECC(fixed, initial, np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6),
            np.uint8(stable) * 255, 5)
    except cv2.error:
        return matrix, False, {
            "attempted": True, "accepted": False, "reason": "ecc_failed",
            "raw_candidate_matrix_center": None,
        }
    if not np.isfinite(correction).all():
        return matrix, False, {
            "attempted": True, "accepted": False, "reason": "non_finite_correction",
            "raw_candidate_matrix_center": None,
        }
    rotation = abs(np.degrees(np.arctan2(correction[1, 0], correction[0, 0])))
    if np.linalg.norm(correction[:, 2]) > 4 or rotation > .5:
        return matrix, False, {
            "attempted": True, "accepted": False, "reason": "correction_exceeds_existing_limit",
            "translation_px": [float(value) for value in correction[:, 2]],
            "rotation_deg": float(rotation),
            "raw_candidate_matrix_center": None,
        }
    corrected = cv2.warpAffine(initial, correction, size,
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    # Score only stable edge neighborhoods, not the much larger white background.
    scoring = (stable > 0) & (cv2.dilate(a | b, kernel) > 0)
    if not scoring.any():
        return matrix, False, {"attempted": True, "accepted": False,
                               "reason": "no_stable_scoring_pixels",
                               "raw_candidate_matrix_center": None}
    before = np.abs(initial.astype(float)-fixed)[scoring].mean()
    after = np.abs(corrected.astype(float)-fixed)[scoring].mean()
    correction = np.vstack([correction, [0., 0., 1.]])
    candidate = np.linalg.inv(scaling) @ np.linalg.inv(correction) @ scaling @ matrix
    correction_target = candidate @ np.linalg.inv(matrix)
    correction_rotation = float(np.degrees(np.arctan2(
        correction_target[1, 0], correction_target[0, 0])))
    errors_before = _point_errors(validation_source, validation_target, matrix)
    errors_after = _point_errors(validation_source, validation_target, candidate)
    before_metrics = _error_metrics(errors_before)
    after_metrics = _error_metrics(errors_after)
    accepted = (
        after < before and
        after_metrics["median_px"] < before_metrics["median_px"] - 1e-3 and
        after_metrics["p95_px"] <= validation_threshold_px
    )
    return (candidate if accepted else matrix), accepted, {
        "attempted": True,
        "accepted": bool(accepted),
        "reason": "independent_validation_improved" if accepted else "no_independent_improvement",
        "correction_translation_ecc_px": [float(value) for value in correction[:2, 2]],
        "correction_translation_target_px": [
            float(value) for value in correction_target[:2, 2]],
        "correction_rotation_ecc_deg": float(rotation),
        "correction_rotation_target_deg": correction_rotation,
        "stable_region_mae_before": float(before),
        "stable_region_mae_after": float(after),
        "raw_candidate_matrix_center": candidate.tolist(),
        "independent_validation_before": before_metrics,
        "independent_validation_after": after_metrics,
    }


def _align_reference(reference, target, cfg):
    roi = roi_mask(target.shape, cfg.roi, cfg.roi_polygon)
    matrix = np.eye(3)
    identical = reference.shape == target.shape and np.array_equal(reference, target)
    fitting_metrics = {}
    validation_metrics = {"count": 0, "median_px": None, "rmse_px": None,
                          "p95_px": None, "max_px": None,
                          "used_for_estimation": False,
                          "used_for_model_selection": False}
    ecc_metrics = {"attempted": False, "accepted": False, "reason": "not_applicable"}
    reasons = []
    validation_status = "VERIFIED" if identical else "UNVERIFIED"
    info = {
        "direction": "ref_to_target",
        "method": "identity" if identical else "user_aligned" if not cfg.registration else "ORB_RANSAC_similarity",
        "verified": bool(identical),
        "validation_status": validation_status,
        "fitting_metrics": fitting_metrics,
        "independent_validation_metrics": validation_metrics,
        "ecc": ecc_metrics,
        "residual_px": 0. if identical else None,
        "refined": False,
        "reason_codes": reasons,
    }
    if identical:
        reasons.append("EXACT_IDENTITY")
    elif not cfg.registration:
        reasons.append("USER_ASSUMED_ALIGNMENT")
    else:
        kr, dr, sr = _features(reference)
        kt, dt, st = _features(target, roi)
        if dr is None or dt is None or len(dr) < 2 or len(dt) < 2:
            raise AlignmentError(
                "공통 특징점이 부족해 정렬할 수 없습니다. 동일 좌표의 이미지라면 정렬 생략을 선택하세요.",
                ("INSUFFICIENT_FEATURES",))
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        forward = matcher.knnMatch(dr, dt, k=2)
        reverse = matcher.knnMatch(dt, dr, k=2)
        reverse_good = {(p[0].trainIdx, p[0].queryIdx) for p in reverse
                        if len(p) == 2 and p[0].distance < .75 * p[1].distance}
        good = [p[0] for p in forward if len(p) == 2 and p[0].distance < .75*p[1].distance
                and (p[0].queryIdx, p[0].trainIdx) in reverse_good]
        if len(good) < 8:
            raise AlignmentError(
                "정렬에 사용할 공통 특징점이 부족합니다. 같은 도면과 비교 영역인지 확인하세요.",
                ("INSUFFICIENT_MATCHES",), {"candidate_matches": len(good)})
        src = np.asarray([kr[m.queryIdx].pt for m in good], dtype=np.float64) / sr
        dst = np.asarray([kt[m.trainIdx].pt for m in good], dtype=np.float64) / st
        validation_indices = _validation_indices(
            len(good), cfg.registration_min_validation_points)
        if len(validation_indices):
            validation_set = set(validation_indices.tolist())
            fit_indices = np.asarray([i for i in range(len(good)) if i not in validation_set])
        else:
            fit_indices = np.arange(len(good))
            reasons.append("INDEPENDENT_VALIDATION_INSUFFICIENT_MATCHES")
        affine, inliers = cv2.estimateAffinePartial2D(
            src[fit_indices], dst[fit_indices], method=cv2.RANSAC,
            ransacReprojThreshold=cfg.registration_validation_threshold_px / st,
            maxIters=5000, confidence=.995)
        if affine is None or inliers is None or not np.isfinite(affine).all():
            raise AlignmentError("공통 부분을 기준으로 이미지를 정렬하지 못했습니다.",
                                 ("TRANSFORM_ESTIMATION_FAILED",),
                                 {"candidate_matches": len(good)})
        keep = inliers.ravel().astype(bool)
        fit_source = src[fit_indices][keep]
        fit_target = dst[fit_indices][keep]
        fit_errors = _point_errors(fit_source, fit_target, np.vstack([affine, [0., 0., 1.]]))
        fit_error_metrics = _error_metrics(fit_errors)
        residual = fit_error_metrics["median_px"]
        scale = float(np.linalg.norm(affine[:, 0]))
        fit_spatial = _spatial_metrics(fit_target, roi)
        coverage = np.asarray(fit_spatial["coverage_xy"])
        if (keep.sum() < 8 or keep.mean() < .3 or residual > cfg.registration_validation_threshold_px or
                not .25 < scale < 4 or min(coverage) < .15):
            raise AlignmentError(
                "정렬 근거가 약하거나 한곳에 몰려 있습니다. 같은 도면과 비교 영역인지 확인하세요.",
                ("WEAK_RANSAC_SUPPORT",),
                {"fitting_metrics": {**fit_error_metrics,
                                     "inlier_count": int(keep.sum()),
                                     "inlier_ratio": float(keep.mean()),
                                     "spatial_distribution": fit_spatial}})
        matrix = np.vstack([affine, [0., 0., 1.]])
        fitting_metrics = {
            **fit_error_metrics,
            "candidate_matches": int(len(fit_indices)),
            "total_mutual_ratio_matches": int(len(good)),
            "inlier_count": int(keep.sum()),
            "inlier_ratio": float(keep.mean()),
            "spatial_distribution": fit_spatial,
        }
        info.update(inliers=int(keep.sum()), inlier_ratio=float(keep.mean()),
                    residual_px=float(residual), coverage=coverage.tolist())

        validation_source = src[validation_indices]
        validation_target = dst[validation_indices]
        if len(validation_indices):
            validation_errors = _point_errors(validation_source, validation_target, matrix)
            validation_error_metrics = _error_metrics(validation_errors)
            validation_spatial = _spatial_metrics(validation_target, roi)
            validation_ratio = float(np.mean(validation_errors <= cfg.registration_validation_threshold_px))
            validation_metrics = {
                **validation_error_metrics,
                "candidate_matches_excluded_from_fit": int(len(validation_indices)),
                "outlier_count": int(np.count_nonzero(
                    validation_errors > cfg.registration_validation_threshold_px)),
                "inlier_residual": _error_metrics(
                    validation_errors[validation_errors <= cfg.registration_validation_threshold_px]),
                "inlier_ratio": validation_ratio,
                "threshold_px": float(cfg.registration_validation_threshold_px),
                "minimum_inlier_ratio": float(cfg.registration_validation_min_inlier_ratio),
                "minimum_spatial_coverage": float(cfg.registration_validation_min_spatial_coverage),
                "minimum_spatial_cells": int(cfg.registration_validation_min_spatial_cells),
                "spatial_distribution": validation_spatial,
                "used_for_estimation": False,
            }
            enough_spatial_support = (
                min(validation_spatial["coverage_xy"]) >=
                cfg.registration_validation_min_spatial_coverage and
                validation_spatial["occupied_grid_cells"] >=
                cfg.registration_validation_min_spatial_cells
            )
            independently_verified = (
                len(validation_indices) >= cfg.registration_min_validation_points and
                validation_error_metrics["median_px"] <= cfg.registration_validation_threshold_px and
                validation_ratio >= cfg.registration_validation_min_inlier_ratio and
                enough_spatial_support
            )
            if not independently_verified:
                raise AlignmentError(
                    "독립 검증 대응점이 기존 3px 기준 또는 ROI 공간 분포를 충족하지 못했습니다. "
                    "추정용 잔차만으로 정합을 성공 처리하지 않습니다.",
                    ("INDEPENDENT_VALIDATION_FAILED",),
                    {"fitting_metrics": fitting_metrics,
                     "independent_validation_metrics": validation_metrics}
                )
            validation_status = "VERIFIED"
            candidate, refined, ecc_metrics = _refine(
                reference, target, matrix, roi, validation_source, validation_target,
                cfg.registration_validation_threshold_px)
            matrix = candidate
            validation_metrics["used_for_model_selection"] = bool(
                ecc_metrics.get("attempted", False))
            reasons.append("HELD_OUT_GEOMETRIC_VALIDATION")
        else:
            validation_status = "UNVERIFIED"
            reasons.append("INDEPENDENT_VALIDATION_INSUFFICIENT_MATCHES")
            refined = False
            ecc_metrics = {"attempted": False, "accepted": False,
                           "reason": "independent_validation_unavailable"}
            fitting_metrics["reliability_source"] = "RANSAC_FIT_ONLY_UNVERIFIED"
        if len(validation_indices):
            final_validation_errors = _point_errors(validation_source, validation_target, matrix)
            validation_metrics["final"] = _error_metrics(final_validation_errors)
            validation_metrics["ecc_candidate"] = ecc_metrics.get("independent_validation_after")
            if validation_metrics["final"]["median_px"] > cfg.registration_validation_threshold_px:
                matrix = np.vstack([affine, [0., 0., 1.]])
                refined = False
                ecc_metrics["accepted"] = False
                ecc_metrics["reason"] = "independent_validation_rejected"
                reasons.append("ECC_REJECTED_BY_INDEPENDENT_VALIDATION")
                validation_metrics["final"] = _error_metrics(
                    _point_errors(validation_source, validation_target, matrix))
        else:
            refined = False
        final_fit_errors = _point_errors(
            fit_source, fit_target, matrix)
        fitting_metrics["final"] = _error_metrics(final_fit_errors)
        info.update(method="ORB_RANSAC_similarity", verified=validation_status == "VERIFIED",
                    validation_status=validation_status,
                    fitting_metrics=fitting_metrics,
                    independent_validation_metrics=validation_metrics,
                    ecc=ecc_metrics, residual_px=float(np.median(final_fit_errors)),
                    refined=bool(refined), reason_codes=reasons)
    if not cfg.registration and not identical:
        info["validation_status"] = "UNVERIFIED"
        info["independent_validation_metrics"] = {
            "count": 0, "median_px": None, "rmse_px": None, "p95_px": None,
            "max_px": None, "used_for_estimation": False,
            "used_for_model_selection": False,
        }
    reliability_source = (
        "EXACT_PIXEL_IDENTITY" if identical else
        "USER_ASSUMED_UNVERIFIED" if not cfg.registration else
        "HELD_OUT_GEOMETRIC_VALIDATION" if validation_status == "VERIFIED" else
        "RANSAC_FIT_ONLY_UNVERIFIED"
    )
    h, w = target.shape[:2]
    aligned = cv2.warpAffine(reference, matrix[:2], (w, h), borderValue=(255, 255, 255))
    overlap = cv2.warpAffine(np.full(reference.shape[:2], 255, np.uint8),
                             matrix[:2], (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    overlap = np.uint8(overlap == 255) * 255
    radius = cfg.pixel_tolerance + 1
    support = cv2.erode(overlap, np.ones((2*radius+1,)*2, np.uint8), borderValue=255)
    reliability_established = (
        identical or not cfg.registration or validation_status == "VERIFIED"
    )
    if cfg.registration and validation_status == "UNVERIFIED":
        spatial = fitting_metrics.get("spatial_distribution", {})
        coverage_xy = spatial.get("coverage_xy", (0., 0.))
        scale = float(np.linalg.norm(matrix[:2, 0]))
        reliability_established = (
            fitting_metrics.get("inlier_count", 0) >= 8 and
            fitting_metrics.get("inlier_ratio", 0.) >= .3 and
            fitting_metrics.get("median_px", float("inf")) <=
            cfg.registration_validation_threshold_px and
            len(coverage_xy) == 2 and min(coverage_xy) >= .15 and
            .25 < scale < 4.
        )
    # Reliable coverage requires a global identity/verified model, or a passing
    # RANSAC fit when independent holdout evidence was unavailable. A skipped
    # registration is accepted only as the caller's explicit coordinate assumption.
    reliable = support.copy() if reliability_established else np.zeros_like(support)
    comparable = cv2.bitwise_and(cv2.bitwise_and(support, reliable), roi)
    if not comparable.any():
        raise AlignmentError("선택한 영역에 Ref와 Target이 함께 존재하는 비교 가능 영역이 없습니다.",
                             ("NO_COMPARABLE_AREA",))
    info.update(
        matrix=matrix.tolist(),
        alignment_status=("SUCCESS" if np.count_nonzero(comparable) == np.count_nonzero(roi) else "PARTIAL"),
        compared_pixels=int(np.count_nonzero(comparable)),
        requested_pixels=int(np.count_nonzero(roi)),
        support_pixels=int(np.count_nonzero(support)),
        reliable_pixels=int(np.count_nonzero(reliable)),
        comparison_coverage=float(np.count_nonzero(comparable)/np.count_nonzero(roi)),
        reliability_source=reliability_source,
        reason_codes=list(dict.fromkeys(reasons)),
    )
    if info["alignment_status"] == "PARTIAL":
        info["reason_codes"].append("REQUESTED_ROI_PARTIALLY_UNSUPPORTED")
    return aligned, support, reliable, roi, info


@measured('registration')
def align_reference_result(reference, target, cfg):
    """Return all masks from the shared alignment implementation."""
    return _align_reference(reference, target, cfg)


def align_reference(reference, target, cfg):
    """Compatibility API: return aligned image, comparable mask, ROI and diagnostics."""
    aligned, support, reliable, roi, info = _align_reference(reference, target, cfg)
    valid = cv2.bitwise_and(cv2.bitwise_and(support, reliable), roi)
    return aligned, valid, roi, info
