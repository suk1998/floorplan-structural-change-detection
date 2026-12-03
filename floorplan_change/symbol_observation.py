"""Independent circle-like symbol observations for architectural drawings."""
from dataclasses import dataclass
import hashlib
import json
import math

import cv2
import numpy as np

from floorplan_change.text_observation import (
    OCRObservationError,
    OCRView,
    make_local_crop_view,
)


class SymbolObservationError(ValueError):
    """Raised when symbol evidence or its coordinate contract is invalid."""


@dataclass(frozen=True)
class SymbolSettings:
    hough_dp: float = 1.2
    hough_canny_threshold: float = 100.
    hough_accumulator_threshold: float = 30.
    min_radius_stroke_widths: float = 3.
    max_radius_frame_fraction: float = .06
    min_center_distance_frame_fraction: float = .008
    ellipse_axis_ratio_max: float = 1.35
    ellipse_circularity_min: float = .55
    divider_angle_tolerance_degrees: float = 20.


def _stable_id(payload):
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), default=str).encode("utf-8")
    return "symbol:" + hashlib.sha256(encoded).hexdigest()[:20]


def _validate_inputs(image, roi_mask):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.ndim != 3 or image.shape[2] != 3):
        raise SymbolObservationError("Symbol input must be a uint8 BGR image.")
    if (not isinstance(roi_mask, np.ndarray) or roi_mask.dtype != np.bool_ or
            roi_mask.shape != image.shape[:2] or not np.any(roi_mask)):
        raise SymbolObservationError("Symbol ROI must be a nonempty boolean mask.")


def _estimate_stroke_width(gray, roi_mask):
    roi_pixels = gray[roi_mask]
    threshold, _ = cv2.threshold(
        roi_pixels.reshape(-1, 1), 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    foreground = (gray <= threshold) & roi_mask
    if not np.any(foreground):
        raise SymbolObservationError("No dark drawing strokes were observed in the ROI.")
    distance = cv2.distanceTransform(
        foreground.astype(np.uint8), cv2.DIST_L2, 5)
    half_widths = distance[foreground]
    return max(1., float(np.median(half_widths) * 2.))


def _sample_ellipse(center, axes, angle_degrees, count=96):
    angles = np.linspace(0., 2. * math.pi, count, endpoint=False)
    local = np.column_stack((
        axes[0] * np.cos(angles) * .5,
        axes[1] * np.sin(angles) * .5,
    ))
    radians = math.radians(angle_degrees)
    rotation = np.asarray([
        [math.cos(radians), -math.sin(radians)],
        [math.sin(radians), math.cos(radians)],
    ])
    return local @ rotation.T + np.asarray(center, dtype=np.float64)


def _bbox(points):
    values = np.asarray(points, dtype=np.float64)
    return [
        float(values[:, 0].min()), float(values[:, 1].min()),
        float(values[:, 0].max()), float(values[:, 1].max()),
    ]


def _support_measurements(points, edge_map, roi_mask, tolerance, *,
                          edge_support_map=None):
    height, width = roi_mask.shape
    if edge_support_map is None:
        radius = max(1, int(math.ceil(tolerance)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        edge_support_map = cv2.dilate(edge_map, kernel)
    support_points = np.rint(points).astype(np.int32)
    x, y = support_points[:, 0], support_points[:, 1]
    inside_frame = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    inside_roi = np.zeros(len(points), dtype=bool)
    frame_indices = np.flatnonzero(inside_frame)
    inside_roi[frame_indices] = roi_mask[y[frame_indices], x[frame_indices]]
    supported = np.zeros(len(points), dtype=bool)
    observed_indices = np.flatnonzero(inside_roi)
    supported[observed_indices] = edge_support_map[
        y[observed_indices], x[observed_indices]] > 0
    observed_count = int(np.count_nonzero(inside_roi))
    return {
        "boundary_edge_support_fraction": (
            float(np.count_nonzero(supported) / observed_count)
            if observed_count else 0.),
        "boundary_roi_visibility_fraction": float(np.mean(inside_roi)),
        "boundary_frame_visibility_fraction": float(np.mean(inside_frame)),
        "roi_truncated": not bool(np.all(inside_roi)),
        "frame_edge_truncated": not bool(np.all(inside_frame)),
    }


def _ellipse_contour_observations(gray, roi_mask, frame_role, frame_id,
                                  coordinate_id, edge_map, edge_support_map,
                                  stroke_width,
                                  settings):
    threshold, _ = cv2.threshold(
        gray[roi_mask].reshape(-1, 1), 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    binary = ((gray <= threshold) & roi_mask).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    print("Contour extraction returned %d contours." % len(contours), flush=True)
    observations = []
    for index, contour in enumerate(contours):
        if len(contour) < 5:
            continue
        area = abs(float(cv2.contourArea(contour)))
        perimeter = float(cv2.arcLength(contour, True))
        if area <= 0. or perimeter <= 0.:
            continue
        (center_x, center_y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
        minor_axis, major_axis = sorted((float(axis_a), float(axis_b)))
        if minor_axis <= 0.:
            continue
        center = [float(center_x), float(center_y)]
        axes = [float(axis_a), float(axis_b)]
        boundary = _sample_ellipse(center, axes, float(angle))
        circularity = min(1., 4. * math.pi * area / (perimeter * perimeter))
        axis_ratio = major_axis / minor_axis
        circle_like = (
            axis_ratio <= settings.ellipse_axis_ratio_max and
            circularity >= settings.ellipse_circularity_min)
        support = _support_measurements(
            boundary, edge_map, roi_mask, max(1., stroke_width),
            edge_support_map=edge_support_map)
        observation = {
            "observation_id": _stable_id({
                "frame_id": frame_id, "source_method": "CONTOUR_ELLIPSE",
                "contour_index": index, "center": center, "axes": axes,
                "angle": float(angle),
            }),
            "source_method": "CONTOUR_ELLIPSE",
            "model_version": "OpenCV findContours+fitEllipse",
            "frame_role": frame_role,
            "frame_id": frame_id,
            "coordinate_id": coordinate_id,
            "native_center_xy": center,
            "native_axes_xy": axes,
            "native_angle_degrees": float(angle),
            "native_bbox_xyxy_edge": _bbox(boundary),
            "native_boundary_polygon": boundary.tolist(),
            "area_native_px2": area,
            "perimeter_native_px": perimeter,
            "circularity": circularity,
            "axis_ratio_major_to_minor": axis_ratio,
            "circle_like": circle_like,
            "recognition_eligibility": (
                "ELIGIBLE_CIRCLE_LIKE"
                if circle_like else "REVIEW_NON_CIRCULAR_CONTOUR"),
            "contour_point_count": int(len(contour)),
            "source_observation_evidence": {
                "source_frame_id": frame_id,
                "source_coordinate_id": coordinate_id,
                "source_native_contour": contour.reshape(-1, 2).tolist(),
                "edge_support_method": "CANNY_LOCAL_NEIGHBORHOOD",
                "edge_support_tolerance_native_px": max(1., stroke_width),
            },
            "lineage": [{
                "source_frame_id": frame_id,
                "source_coordinate_id": coordinate_id,
                "source_method": "CONTOUR_EXTRACTION",
            }],
            "internal_dividers": [],
            **support,
        }
        observations.append(observation)
    return observations


def _hough_circle_observations(gray, roi_mask, frame_role, frame_id,
                               coordinate_id, edge_map, edge_support_map,
                               stroke_width,
                               settings):
    radius_min = max(
        2, int(round(stroke_width * settings.min_radius_stroke_widths)))
    radius_max = max(
        radius_min + 1,
        int(round(min(gray.shape) * settings.max_radius_frame_fraction)))
    min_distance = max(
        1, int(round(min(gray.shape) *
                     settings.min_center_distance_frame_fraction)))
    masked_gray = gray.copy()
    masked_gray[~roi_mask] = 255
    sigma = max(.5, stroke_width * .75)
    blurred = cv2.GaussianBlur(masked_gray, (0, 0), sigmaX=sigma)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=settings.hough_dp,
        minDist=min_distance, param1=settings.hough_canny_threshold,
        param2=settings.hough_accumulator_threshold,
        minRadius=radius_min, maxRadius=radius_max)
    if circles is None:
        return [], {
            "min_radius_native_px": radius_min,
            "max_radius_native_px": radius_max,
            "min_center_distance_native_px": min_distance,
            "blur_sigma_native_px": sigma,
        }

    observations = []
    for index, circle in enumerate(circles[0]):
        center_x, center_y, radius = (float(item) for item in circle)
        center = [center_x, center_y]
        axes = [2. * radius, 2. * radius]
        boundary = _sample_ellipse(center, axes, 0.)
        bbox = _bbox(boundary)
        left = max(0, int(math.floor(bbox[0])))
        top = max(0, int(math.floor(bbox[1])))
        right = min(gray.shape[1], int(math.ceil(bbox[2])))
        bottom = min(gray.shape[0], int(math.ceil(bbox[3])))
        if left >= right or top >= bottom or not np.any(roi_mask[top:bottom, left:right]):
            continue
        support = _support_measurements(
            boundary, edge_map, roi_mask, max(1., stroke_width),
            edge_support_map=edge_support_map)
        observations.append({
            "observation_id": _stable_id({
                "frame_id": frame_id, "source_method": "HOUGH_CIRCLE",
                "index": index, "center": center, "radius": radius,
            }),
            "source_method": "HOUGH_CIRCLE",
            "model_version": "OpenCV HoughCircles",
            "frame_role": frame_role,
            "frame_id": frame_id,
            "coordinate_id": coordinate_id,
            "native_center_xy": center,
            "native_radius_px": radius,
            "native_axes_xy": axes,
            "native_angle_degrees": 0.,
            "native_bbox_xyxy_edge": bbox,
            "native_boundary_polygon": boundary.tolist(),
            "area_native_px2": math.pi * radius * radius,
            "perimeter_native_px": 2. * math.pi * radius,
            "circularity": None,
            "axis_ratio_major_to_minor": 1.,
            "circle_like": True,
            "recognition_eligibility": "ELIGIBLE_CIRCLE_LIKE",
            "source_observation_evidence": {
                "source_frame_id": frame_id,
                "source_coordinate_id": coordinate_id,
                "edge_support_method": "CANNY_LOCAL_NEIGHBORHOOD",
                "edge_support_tolerance_native_px": max(1., stroke_width),
            },
            "lineage": [{
                "source_frame_id": frame_id,
                "source_coordinate_id": coordinate_id,
                "source_method": "HOUGH_CIRCLE_TRANSFORM",
            }],
            "internal_dividers": [],
            **support,
        })
    return observations, {
        "min_radius_native_px": radius_min,
        "max_radius_native_px": radius_max,
        "min_center_distance_native_px": min_distance,
        "blur_sigma_native_px": sigma,
    }


def _line_observations(gray, roi_mask, stroke_width, min_radius):
    masked_gray = gray.copy()
    masked_gray[~roi_mask] = 255
    edges = cv2.Canny(masked_gray, 50, 150)
    min_length = max(3, int(round(min_radius * .5)))
    max_gap = max(1, int(round(stroke_width)))
    threshold = max(4, int(round(stroke_width * 2.)))
    lines = cv2.HoughLinesP(
        edges, 1., math.pi / 180., threshold=threshold,
        minLineLength=min_length, maxLineGap=max_gap)
    values = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = (float(value) for value in line)
            length = math.hypot(x2 - x1, y2 - y1)
            if length <= 0.:
                continue
            values.append({
                "native_endpoints_xy": [[x1, y1], [x2, y2]],
                "length_native_px": length,
                "orientation_degrees": math.degrees(
                    math.atan2(y2 - y1, x2 - x1)) % 180.,
            })
    return values, {
        "threshold_votes": threshold,
        "min_line_length_native_px": min_length,
        "max_line_gap_native_px": max_gap,
    }


def _associate_dividers(observations, lines, settings):
    line_midpoints = np.asarray([
        np.mean(item["native_endpoints_xy"], axis=0) for item in lines
    ], dtype=float).reshape(-1, 2)
    for observation in observations:
        if not observation["circle_like"]:
            continue
        center = np.asarray(observation["native_center_xy"], dtype=float)
        axes = np.asarray(observation["native_axes_xy"], dtype=float)
        angle = math.radians(observation["native_angle_degrees"])
        rotation = np.asarray([
            [math.cos(angle), math.sin(angle)],
            [-math.sin(angle), math.cos(angle)],
        ])
        min_axis = float(min(axes))
        max_axis = float(max(axes))
        x1, y1, x2, y2 = observation["native_bbox_xyxy_edge"]
        nearby_indices = np.flatnonzero(
            (line_midpoints[:, 0] >= x1) & (line_midpoints[:, 0] <= x2) &
            (line_midpoints[:, 1] >= y1) & (line_midpoints[:, 1] <= y2))
        for line_index in nearby_indices:
            line = lines[int(line_index)]
            endpoints = np.asarray(line["native_endpoints_xy"], dtype=float)
            midpoint = endpoints.mean(axis=0)
            local = (endpoints - center) @ rotation.T
            midpoint_local = (midpoint - center) @ rotation.T
            normalized_midpoint = np.linalg.norm(
                midpoint_local / np.maximum(axes * .5, 1.))
            endpoint_radii = np.linalg.norm(
                local / np.maximum(axes * .5, 1.), axis=1)
            if (line["length_native_px"] < .35 * min_axis or
                    normalized_midpoint > .65 or np.max(endpoint_radii) > 1.15):
                continue
            divider = {
                **line,
                "candidate_status": "POSSIBLE_INTERNAL_DIVIDER",
                "source_method": "HOUGH_LINE_SEGMENT",
                "center_distance_native_px": float(
                    np.linalg.norm(midpoint - center)),
                "horizontal_for_crop": (
                    min(line["orientation_degrees"],
                        180. - line["orientation_degrees"]) <=
                    settings.divider_angle_tolerance_degrees),
            }
            observation["internal_dividers"].append(divider)
        observation["internal_dividers"].sort(
            key=lambda item: (
                not item["horizontal_for_crop"],
                item["center_distance_native_px"],
                -item["length_native_px"]))


def observe_symbols(image, roi_mask, *, frame_role, frame_id, coordinate_id,
                    settings=None):
    _validate_inputs(image, roi_mask)
    settings = settings or SymbolSettings()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    stroke_width = _estimate_stroke_width(gray, roi_mask)
    edge_input = gray.copy()
    edge_input[~roi_mask] = 255
    edges = cv2.Canny(edge_input, 50, 150)
    support_radius = max(1, int(math.ceil(stroke_width)))
    support_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * support_radius + 1, 2 * support_radius + 1))
    edge_support_map = cv2.dilate(edges, support_kernel)
    hough_observations, hough_settings = _hough_circle_observations(
        gray, roi_mask, frame_role, frame_id, coordinate_id, edges,
        edge_support_map,
        stroke_width, settings)
    ellipse_observations = _ellipse_contour_observations(
        gray, roi_mask, frame_role, frame_id, coordinate_id, edges,
        edge_support_map,
        stroke_width, settings)
    line_observations, line_settings = _line_observations(
        gray, roi_mask, stroke_width, hough_settings["min_radius_native_px"])
    _associate_dividers(
        hough_observations + ellipse_observations, line_observations, settings)
    return {
        "frame_role": frame_role,
        "frame_id": frame_id,
        "coordinate_id": coordinate_id,
        "execution_status": "SUCCEEDED",
        "observation_status": (
            "OBSERVATIONS_CAPTURED"
            if hough_observations or ellipse_observations else "NO_OBSERVATION"),
        "comparison_status": "NOT_EVALUATED",
        "candidate_status": "NOT_APPLICABLE",
        "roi_status": "PROCESSED",
        "roi_pixel_count": int(np.count_nonzero(roi_mask)),
        "stroke_width_estimate_native_px": stroke_width,
        "settings": {
            "initial": settings.__dict__,
            "hough_derived": hough_settings,
            "line_derived": line_settings,
            "ellipse_classification": {
                "axis_ratio_max": settings.ellipse_axis_ratio_max,
                "circularity_min": settings.ellipse_circularity_min,
            },
            "raster_comparable_mask_applied": False,
        },
        "hough_observations": hough_observations,
        "contour_ellipse_observations": ellipse_observations,
        "line_observations": line_observations,
        "runtime_status": "MEASURED_BY_CALLER",
    }


def _box_iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0., min(ax2, bx2) - max(ax1, bx1)) * max(
        0., min(ay2, by2) - max(ay1, by1))
    area_a = max(0., ax2 - ax1) * max(0., ay2 - ay1)
    area_b = max(0., bx2 - bx1) * max(0., by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.


def link_symbol_observations(observations, *, iou_threshold=.5):
    if not math.isfinite(iou_threshold) or not 0. < iou_threshold <= 1.:
        raise SymbolObservationError("Symbol overlap threshold must be in (0, 1].")
    links = []
    hough_observations = [
        item for item in observations
        if item["source_method"] == "HOUGH_CIRCLE"
    ]
    ellipse_observations = [
        item for item in observations
        if item["source_method"] == "CONTOUR_ELLIPSE"
    ]
    ellipse_boxes = np.asarray([
        item["native_bbox_xyxy_edge"] for item in ellipse_observations
    ], dtype=float).reshape(-1, 4)
    ellipse_areas = np.maximum(0., ellipse_boxes[:, 2] - ellipse_boxes[:, 0]) * np.maximum(
        0., ellipse_boxes[:, 3] - ellipse_boxes[:, 1])
    for hough in hough_observations:
        box = np.asarray(hough["native_bbox_xyxy_edge"], dtype=float)
        if len(ellipse_boxes):
            intersection = np.maximum(
                0., np.minimum(box[2:], ellipse_boxes[:, 2:]) -
                np.maximum(box[:2], ellipse_boxes[:, :2]))
            intersection_area = intersection[:, 0] * intersection[:, 1]
            hough_area = max(0., box[2] - box[0]) * max(
                0., box[3] - box[1])
            union = hough_area + ellipse_areas - intersection_area
            ious = np.divide(
                intersection_area, union,
                out=np.zeros_like(intersection_area), where=union > 0.)
            matched_indices = np.flatnonzero(ious >= iou_threshold)
            matches = [
                {"observation_id": ellipse_observations[index]["observation_id"],
                 "bbox_iou": float(ious[index])}
                for index in matched_indices
            ]
        else:
            matches = []
        if matches:
            links.append({
                "link_status": "SPATIAL_OVERLAP_DIAGNOSTIC",
                "observation_ids": [
                    hough["observation_id"],
                    *[item["observation_id"] for item in matches],
                ],
                "source_methods": ["HOUGH_CIRCLE", "CONTOUR_ELLIPSE"],
                "matches": matches,
                "observations_discarded": False,
            })
    return links


def make_symbol_crop_views(image, roi_mask, observation, *,
                           enlargement_scale=2., padding_fraction=.15):
    if observation.get("recognition_eligibility") != "ELIGIBLE_CIRCLE_LIKE":
        return []
    bbox = observation["native_bbox_xyxy_edge"]
    symbol_id = observation["observation_id"]
    full = make_local_crop_view(
        image, roi_mask, bbox, scale=1., padding_fraction=padding_fraction,
        view_id=symbol_id + "-full")
    enlarged = make_local_crop_view(
        image, roi_mask, bbox, scale=enlargement_scale,
        padding_fraction=padding_fraction, view_id=symbol_id + "-enlarged")
    views = [
        OCRView(full.view_id, "SYMBOL_FULL_CROP", full.image,
                full.native_to_view,
                {**full.metadata, "symbol_observation_id": symbol_id,
                 "input_kind": "ORIGINAL_NATIVE_CROP"}),
        OCRView(enlarged.view_id, "SYMBOL_ENLARGED_CROP", enlarged.image,
                enlarged.native_to_view,
                {**enlarged.metadata, "symbol_observation_id": symbol_id,
                 "input_kind": "RESIZED_NATIVE_CROP",
                 "enlargement_scale": enlargement_scale}),
    ]
    divider_candidates = [
        item for item in observation.get("internal_dividers", [])
        if item.get("horizontal_for_crop")
    ]
    if not divider_candidates:
        return views
    selected = divider_candidates[0]
    x1, y1, x2, y2 = (float(value) for value in bbox)
    split_y = float(np.mean([
        selected["native_endpoints_xy"][0][1],
        selected["native_endpoints_xy"][1][1],
    ]))
    split_y = min(y2, max(y1, split_y))
    if split_y <= y1 or split_y >= y2:
        return views
    for label, half_box in (
            ("upper", [x1, y1, x2, split_y]),
            ("lower", [x1, split_y, x2, y2])):
        crop = make_local_crop_view(
            image, roi_mask, half_box, scale=enlargement_scale,
            padding_fraction=0.,
            view_id=symbol_id + "-" + label)
        views.append(OCRView(
            crop.view_id,
            "SYMBOL_UPPER_HALF_CROP" if label == "upper"
            else "SYMBOL_LOWER_HALF_CROP",
            crop.image, crop.native_to_view,
            {**crop.metadata, "symbol_observation_id": symbol_id,
             "input_kind": "DIVIDER_PARTITIONED_ENLARGED_CROP",
             "divider": selected},
        ))
    return views

