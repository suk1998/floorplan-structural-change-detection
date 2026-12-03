"""Independent contour and connected-region observations for change evidence."""
from dataclasses import dataclass
import hashlib
import json
import math
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .contracts import AlignmentResult
from .coordinates import (
    edge_to_opencv_center_transform,
    transform_mask,
    transform_points,
)


@dataclass(frozen=True)
class GeometrySettings:
    connectivity: int = 8
    approximation_epsilon_px: float = 1.25

    def __post_init__(self):
        if isinstance(self.connectivity, bool) or self.connectivity != 8:
            raise ValueError("Geometry connectivity is fixed to 8.")
        if (isinstance(self.approximation_epsilon_px, bool) or
                not isinstance(self.approximation_epsilon_px, (int, float)) or
                not math.isfinite(self.approximation_epsilon_px) or
                self.approximation_epsilon_px <= 0):
            raise ValueError("approximation_epsilon_px must be positive and finite.")


def _stable_id(prefix, payload):
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return prefix + ":" + hashlib.sha256(encoded).hexdigest()[:16]


def _as_gray(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Geometry input must be a uint8 image.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError("Geometry input must be grayscale or BGR.")


def _contour_label(contour, labels):
    for x, y in contour.reshape(-1, 2):
        label = int(labels[y, x])
        if label:
            return label
        x1, x2 = max(0, x - 1), min(labels.shape[1], x + 2)
        y1, y2 = max(0, y - 1), min(labels.shape[0], y + 2)
        nonzero = labels[y1:y2, x1:x2]
        values = nonzero[nonzero > 0]
        if values.size:
            return int(values[0])
    return 0


def _approximate_ring(contour, epsilon):
    perimeter = float(cv2.arcLength(contour, True))
    approximation = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    return (approximation.astype(np.float64) + 0.5).tolist(), perimeter


def _principal_axis(outer_contours):
    points = np.concatenate(
        [contour.reshape(-1, 2).astype(np.float64) for contour in outer_contours],
        axis=0)
    if len(points) < 2:
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points.T))
    if not np.isfinite(eigenvalues).all() or eigenvalues[-1] <= 0:
        return None
    if eigenvalues[-1] - eigenvalues[0] <= 1e-9 * eigenvalues[-1]:
        return None
    vector = eigenvectors[:, -1]
    return float(math.degrees(math.atan2(vector[1], vector[0])) % 180.)


def _region_geometry(mask, roi_boundary, settings, role, frame_id, coordinate_id,
                     source_sha256, transform_id=None, source_labels=None,
                     source_label_to_id=None):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        np.uint8(mask), connectivity=settings.connectivity)
    contours, hierarchy = cv2.findContours(
        np.uint8(mask).copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer_by_label = {}
    holes_by_label = {}
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            label = _contour_label(contour, labels)
            parent = int(hierarchy[0, index, 3])
            if parent < 0:
                outer_by_label.setdefault(label, []).append((index, contour))
            else:
                holes_by_label.setdefault(label, []).append((index, contour))

    touching_labels = set(
        int(value) for value in np.unique(labels[roi_boundary]) if value)
    source_ids_by_label = {}
    if source_labels is not None and source_label_to_id is not None:
        valid = (labels > 0) & (source_labels > 0)
        if np.any(valid):
            label_pairs = np.unique(
                np.column_stack((labels[valid], source_labels[valid])), axis=0)
            for region_label, source_label in label_pairs:
                source_ids_by_label.setdefault(int(region_label), set()).update(
                    source_label_to_id.get(int(source_label), []))

    observations = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area <= 0:
            continue
        external = outer_by_label.get(label, [])
        if not external:
            continue
        outer_rings = []
        perimeter = 0.
        for _, contour in external:
            ring, length = _approximate_ring(
                contour, settings.approximation_epsilon_px)
            if len(ring) < 3:
                ring = [
                    [float(x), float(y)],
                    [float(x + width), float(y)],
                    [float(x + width), float(y + height)],
                    [float(x), float(y + height)],
                ]
            outer_rings.append(ring)
            perimeter += length
        hole_rings = []
        for _, contour in holes_by_label.get(label, []):
            ring, length = _approximate_ring(
                contour, settings.approximation_epsilon_px)
            if len(ring) >= 3:
                hole_rings.append(ring)
                perimeter += length

        touches_roi_boundary = label in touching_labels
        touches_frame_edge = bool(
            x == 0 or y == 0 or x + width == mask.shape[1] or
            y + height == mask.shape[0])
        bbox = [float(x), float(y), float(x + width), float(y + height)]
        center = [float(centers[label, 0] + .5), float(centers[label, 1] + .5)]
        source_id = sorted(source_ids_by_label.get(label, set()))
        observation_id = f"geometry:{role.lower()}:{label:06d}"
        observation = {
            "evidence_id": observation_id,
            "source_method": "Otsu_Connected_Contours",
            "role": role,
            "frame_id": frame_id,
            "coordinate_id": coordinate_id,
            "geometry_type": "CONNECTED_INK_REGION",
            "bbox_xyxy_edge": bbox,
            "outer_rings_native_edge": outer_rings,
            "hole_rings_native_edge": hole_rings,
            "measurements": {
                "pixel_area_px2": area,
                "contour_perimeter_px": perimeter,
                "centroid_native_edge": center,
                "orientation_degrees_mod_180": _principal_axis(
                    [contour for _, contour in external]),
                "aspect_ratio_bbox_width_over_height": (
                    float(width / height) if height else None),
                "polygon_area_px2": 0.,
                "hole_count": len(hole_rings),
            },
            "boundary": {
                "contour_representation_closed": True,
                "truncated_by_requested_roi": touches_roi_boundary,
                "touches_frame_edge": touches_frame_edge,
                "closed_observation_supported": (
                    not touches_roi_boundary and not touches_frame_edge),
            },
            "parent_evidence_ids": source_id,
            "lineage": {
                "source_sha256": source_sha256,
                "threshold": "per-frame global Otsu, THRESH_BINARY_INV",
                "connectivity": settings.connectivity,
                "contour_mode": "RETR_CCOMP",
                "polygon_approximation_epsilon_px": (
                    settings.approximation_epsilon_px),
                "alignment_transform_id": transform_id,
            },
        }
        # A contour's approximated area is distinct from the exact component pixel count.
        polygon_area = 0.
        for ring in outer_rings:
            polygon_area += abs(cv2.contourArea(np.asarray(ring, dtype=np.float32)))
        for ring in hole_rings:
            polygon_area -= abs(cv2.contourArea(np.asarray(ring, dtype=np.float32)))
        observation["measurements"]["polygon_area_px2"] = float(max(0., polygon_area))
        observations.append(observation)
    return labels, observations


def _roi_boundary(mask):
    eroded = cv2.erode(
        np.uint8(mask), np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & (eroded == 0)


def extract_geometry_observations(image, role, frame_id, coordinate_id,
                                  source_sha256, observation_mask, settings=None):
    """Observe Otsu regions and return contours, labels, and their binary mask."""
    settings = settings or GeometrySettings()
    gray = _as_gray(image)
    if role not in ("REFERENCE", "TARGET"):
        raise ValueError("role must be REFERENCE or TARGET.")
    if not frame_id or not coordinate_id or not source_sha256:
        raise ValueError("Frame, coordinate, and source identifiers are required.")
    if (not isinstance(observation_mask, np.ndarray) or
            observation_mask.dtype != np.bool_ or
            observation_mask.shape != gray.shape):
        raise ValueError("Observation mask must be boolean and match the image.")
    threshold, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    foreground = (binary > 0) & observation_mask
    labels, observations = _region_geometry(
        foreground, _roi_boundary(observation_mask), settings, role,
        frame_id, coordinate_id, source_sha256)
    return {
        "threshold_value": float(threshold),
        "binary_mask": foreground,
        "labels": labels,
        "observations": observations,
        "observed_pixels": int(np.count_nonzero(foreground)),
        "observation_mask_pixels": int(np.count_nonzero(observation_mask)),
    }


def _warp_labels(labels, transform):
    center_transform = edge_to_opencv_center_transform(transform.matrix)
    warped = cv2.warpAffine(
        labels.astype(np.float32), center_transform[:2],
        (int(transform.destination.width), int(transform.destination.height)),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.rint(warped).astype(np.int32)


def _project_observations(observations, transform):
    projected = []
    for observation in observations:
        item = dict(observation)
        outer = [
            transform_points(ring, transform, source=transform.source,
                            destination=transform.destination).tolist()
            for ring in observation["outer_rings_native_edge"]
        ]
        holes = [
            transform_points(ring, transform, source=transform.source,
                            destination=transform.destination).tolist()
            for ring in observation["hole_rings_native_edge"]
        ]
        bbox = np.asarray(observation["bbox_xyxy_edge"], dtype=np.float64)
        corners = np.asarray([
            [bbox[0], bbox[1]], [bbox[2], bbox[1]],
            [bbox[2], bbox[3]], [bbox[0], bbox[3]],
        ])
        projected_bbox = transform_points(
            corners, transform, source=transform.source,
            destination=transform.destination)
        item["projected_location"] = {
            "location_type": "PROJECTED",
            "coordinate_id": transform.destination.coordinate_id,
            "outer_rings_target_edge": outer,
            "hole_rings_target_edge": holes,
            "bbox_polygon_target_edge": projected_bbox.tolist(),
            "alignment_transform_id": transform.transform_id,
        }
        projected.append(item)
    return projected


def _region_candidates(mask, role, roi_boundary, labels, source_label_to_id,
                       frame_id, coordinate_id, source_sha256, transform_id,
                       settings):
    candidate_labels, observations = _region_geometry(
        mask, roi_boundary, settings, role, frame_id, coordinate_id,
        source_sha256, transform_id, labels, source_label_to_id)
    candidates = []
    for observation in observations:
        label = int(observation["evidence_id"].rsplit(":", 1)[1])
        source_ids = observation["parent_evidence_ids"]
        candidate_id = _stable_id("geometry-candidate", {
            "role": role,
            "source_sha256": source_sha256,
            "parent_evidence_ids": source_ids,
            "bbox": observation["bbox_xyxy_edge"],
        })
        candidates.append({
            "candidate_id": candidate_id,
            "source_method": "Otsu_Connected_Contours",
            "relation_hypothesis": role,
            "status": "REVIEW",
            "geometry_coordinate_id": coordinate_id,
            "geometry_type": "CHANGED_CONNECTED_REGION",
            "bbox_xyxy_edge": observation["bbox_xyxy_edge"],
            "outer_rings_target_edge": observation["outer_rings_native_edge"],
            "hole_rings_target_edge": observation["hole_rings_native_edge"],
            "measurements": observation["measurements"],
            "boundary": observation["boundary"],
            "region_label": label,
            "parent_evidence_ids": source_ids,
            "reason": (
                "Exact set difference of independently thresholded region masks; "
                "not confirmed as a real drawing change."),
            "lineage": {
                "source_sha256": source_sha256,
                "alignment_transform_id": transform_id,
                "parent_evidence_ids": source_ids,
                "truncated_by_requested_roi": (
                    observation["boundary"]["truncated_by_requested_roi"]),
            },
        })
    candidates.sort(key=lambda item: item["candidate_id"])
    return candidate_labels, candidates


def _mask_sha256(mask):
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def run_geometry_comparison(reference_frame, target_frame, alignment, settings=None):
    """Run independent region observation and contour-set differences."""
    settings = settings or GeometrySettings()
    started = time.perf_counter()
    base = {
        "source_method": "Otsu_Connected_Contours",
        "settings": {
            "threshold": "per-frame global Otsu, THRESH_BINARY_INV",
            "morphology": None,
            "connectivity": settings.connectivity,
            "contour_mode": "RETR_CCOMP",
            "chain_approximation": "CHAIN_APPROX_SIMPLE",
            "polygon_approximation_epsilon_px": settings.approximation_epsilon_px,
            "minimum_component_area_px2": None,
        },
    }
    empty_mask = np.zeros(target_frame.image.shape[:2], dtype=bool)
    if (not isinstance(alignment, AlignmentResult) or
            alignment.status == "FAILED" or
            alignment.reference_to_target is None or
            alignment.target_to_reference is None):
        return {
            **base,
            "path_run": {
                "execution_status": "NOT_RUN",
                "observation_status": "NOT_RUN",
                "comparison_status": "NOT_COMPARABLE",
                "candidate_status": "NOT_EVALUATED",
                "reason": "No valid Stage 05 transform is available.",
                "runtime_seconds": time.perf_counter() - started,
            },
            "reference_observations": [],
            "target_observations": [],
            "projected_reference_observations": [],
            "candidates": [],
            "added_mask": empty_mask,
            "removed_mask": empty_mask.copy(),
            "coverage_mask": empty_mask.copy(),
        }

    transform = alignment.reference_to_target
    if (reference_frame.frame_id != alignment.reference_frame_id or
            target_frame.frame_id != alignment.target_frame_id or
            reference_frame.native_coordinate != transform.source or
            target_frame.native_coordinate != transform.destination or
            alignment.comparison_coordinate_id !=
            target_frame.native_coordinate.coordinate_id):
        raise ValueError("Frame and Stage 05 transform contracts do not match.")

    requested = alignment.requested_mask
    requested_count = int(np.count_nonzero(requested))
    projected_support = transform_mask(
        np.ones(reference_frame.image.shape[:2], dtype=bool), transform,
        source=transform.source, destination=transform.destination)
    coverage = requested & projected_support
    coverage_count = int(np.count_nonzero(coverage))
    if not requested_count or not coverage_count:
        return {
            **base,
            "path_run": {
                "execution_status": "SUCCEEDED",
                "observation_status": "NOT_RUN",
                "comparison_status": "NOT_COMPARABLE",
                "candidate_status": "NOT_EVALUATED",
                "reason": "No requested pixels have projected Reference-frame support.",
                "coverage": {
                    "requested_pixels": requested_count,
                    "valid_pair_pixels": coverage_count,
                    "ratio": 0. if not requested_count else coverage_count / requested_count,
                    "mask_sha256": _mask_sha256(coverage),
                    "used_raster_comparable_mask": False,
                },
                "runtime_seconds": time.perf_counter() - started,
            },
            "reference_observations": [],
            "target_observations": [],
            "projected_reference_observations": [],
            "candidates": [],
            "added_mask": empty_mask,
            "removed_mask": empty_mask.copy(),
            "coverage_mask": coverage,
        }

    reference_roi = transform_mask(
        coverage, alignment.target_to_reference,
        source=transform.destination, destination=transform.source)
    reference_result = extract_geometry_observations(
        reference_frame.image, "REFERENCE",
        reference_frame.frame_id, reference_frame.native_coordinate.coordinate_id,
        reference_frame.source_sha256, reference_roi, settings)
    target_result = extract_geometry_observations(
        target_frame.image, "TARGET",
        target_frame.frame_id, target_frame.native_coordinate.coordinate_id,
        target_frame.source_sha256, coverage, settings)

    reference_mask_target = transform_mask(
        reference_result["binary_mask"], transform,
        source=transform.source, destination=transform.destination) & coverage
    target_mask = target_result["binary_mask"] & coverage
    projected_reference_labels = _warp_labels(reference_result["labels"], transform)
    projected_reference_labels[~coverage] = 0
    added_mask = target_mask & ~reference_mask_target
    removed_mask = reference_mask_target & ~target_mask
    boundary = _roi_boundary(coverage)

    reference_label_to_id = {
        int(item["evidence_id"].rsplit(":", 1)[1]): [item["evidence_id"]]
        for item in reference_result["observations"]
    }
    target_label_to_id = {
        int(item["evidence_id"].rsplit(":", 1)[1]): [item["evidence_id"]]
        for item in target_result["observations"]
    }
    added_labels, added_candidates = _region_candidates(
        added_mask, "ADDED_GEOMETRY_REGION", boundary, target_result["labels"],
        target_label_to_id, target_frame.frame_id,
        target_frame.native_coordinate.coordinate_id,
        target_frame.source_sha256, transform.transform_id, settings)
    removed_labels, removed_candidates = _region_candidates(
        removed_mask, "REMOVED_GEOMETRY_REGION", boundary,
        projected_reference_labels, reference_label_to_id,
        target_frame.frame_id, target_frame.native_coordinate.coordinate_id,
        reference_frame.source_sha256, transform.transform_id, settings)
    candidates = added_candidates + removed_candidates
    candidates.sort(key=lambda item: item["candidate_id"])

    projected_reference = _project_observations(
        reference_result["observations"], transform)
    if coverage_count == requested_count:
        comparison_status = "COMPARABLE"
    else:
        comparison_status = "PARTIALLY_COMPARABLE"
    if reference_result["observations"] and target_result["observations"]:
        observation_status = "OBSERVED"
    elif reference_result["observations"] or target_result["observations"]:
        observation_status = "PARTIAL"
    else:
        observation_status = "NO_OBSERVATION"
    path_run = {
        "run_id": _stable_id("geometry-run", {
            "reference_sha256": reference_frame.source_sha256,
            "target_sha256": target_frame.source_sha256,
            "transform_id": transform.transform_id,
            "settings": base["settings"],
        }),
        "source_method": base["source_method"],
        "execution_status": "SUCCEEDED",
        "observation_status": observation_status,
        "comparison_status": comparison_status,
        "candidate_status": "GENERATED" if candidates else "NONE",
        "alignment_status": alignment.status,
        "alignment_validation_status": alignment.validation_status,
        "alignment_transform_id": transform.transform_id,
        "reference_frame_id": reference_frame.frame_id,
        "target_frame_id": target_frame.frame_id,
        "reference_coordinate_id": reference_frame.native_coordinate.coordinate_id,
        "target_coordinate_id": target_frame.native_coordinate.coordinate_id,
        "coverage": {
            "requested_pixels": requested_count,
            "valid_pair_pixels": coverage_count,
            "ratio": coverage_count / requested_count,
            "mask_sha256": _mask_sha256(coverage),
            "used_raster_comparable_mask": False,
        },
        "reference_threshold": reference_result["threshold_value"],
        "target_threshold": target_result["threshold_value"],
        "reference_observation_count": len(reference_result["observations"]),
        "target_observation_count": len(target_result["observations"]),
        "added_region_count": len(added_candidates),
        "removed_region_count": len(removed_candidates),
        "candidate_count": len(candidates),
        "added_pixels": int(np.count_nonzero(added_mask)),
        "removed_pixels": int(np.count_nonzero(removed_mask)),
        "runtime_seconds": time.perf_counter() - started,
    }
    return {
        **base,
        "path_run": path_run,
        "reference_observations": reference_result["observations"],
        "target_observations": target_result["observations"],
        "projected_reference_observations": projected_reference,
        "candidates": candidates,
        "reference_mask_target": reference_mask_target,
        "target_mask": target_mask,
        "added_mask": added_mask,
        "removed_mask": removed_mask,
        "added_labels": added_labels,
        "removed_labels": removed_labels,
        "coverage_mask": coverage,
    }


_SHAPE_NUMERIC_TOLERANCE = 1e-9


def _ring_metrics(rings):
    area = 0.
    perimeter = 0.
    weighted_x = 0.
    weighted_y = 0.
    centroid_weight = 0.
    vertices = []
    for sign, collection in ((1., rings["outer"]), (-1., rings["holes"])):
        for ring in collection:
            points = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
            if len(points) < 3:
                continue
            contour = np.ascontiguousarray(
                points.astype(np.float32).reshape(-1, 1, 2))
            ring_area = abs(float(cv2.contourArea(contour)))
            moments = cv2.moments(contour)
            area += sign * ring_area
            perimeter += float(cv2.arcLength(contour, True))
            if ring_area > _SHAPE_NUMERIC_TOLERANCE and moments["m00"]:
                weighted_x += sign * ring_area * moments["m10"] / moments["m00"]
                weighted_y += sign * ring_area * moments["m01"] / moments["m00"]
                centroid_weight += sign * ring_area
            vertices.append(points)
    if abs(centroid_weight) > _SHAPE_NUMERIC_TOLERANCE:
        centroid = [float(weighted_x / centroid_weight),
                    float(weighted_y / centroid_weight)]
    elif vertices:
        centroid = np.concatenate(vertices, axis=0).mean(axis=0).tolist()
        centroid = [float(centroid[0]), float(centroid[1])]
    else:
        centroid = None
    return {
        "area_px2": float(max(0., area)),
        "perimeter_px": float(perimeter),
        "centroid_target_edge": centroid,
        "vertices": vertices,
        "outer_ring_count": len(rings["outer"]),
        "hole_count": len(rings["holes"]),
    }


def _shape_record(observation, projected_reference=False):
    if projected_reference:
        location = observation["projected_location"]
        rings = {
            "outer": location["outer_rings_target_edge"],
            "holes": location["hole_rings_target_edge"],
        }
        coordinate_id = location["coordinate_id"]
    else:
        rings = {
            "outer": observation["outer_rings_native_edge"],
            "holes": observation["hole_rings_native_edge"],
        }
        coordinate_id = observation["coordinate_id"]
    metrics = _ring_metrics(rings)
    if metrics["vertices"]:
        points = np.concatenate(metrics["vertices"], axis=0)
        bbox = [
            float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max()),
        ]
    else:
        bbox = None
    return {
        "evidence_id": observation["evidence_id"],
        "coordinate_id": coordinate_id,
        "source_sha256": observation["lineage"]["source_sha256"],
        "rings": rings,
        "bbox_xyxy_edge": bbox,
        **metrics,
    }


def _nearest_shape_pairs(reference_shapes, target_shapes):
    if not reference_shapes or not target_shapes:
        return set()
    reference_centers = np.asarray(
        [item["centroid_target_edge"] for item in reference_shapes],
        dtype=np.float64)
    target_centers = np.asarray(
        [item["centroid_target_edge"] for item in target_shapes],
        dtype=np.float64)
    target_tree = cKDTree(target_centers)
    reference_tree = cKDTree(reference_centers)
    pairs = set()

    def add_nearest(tree, points, reverse=False):
        distances, _ = tree.query(points, k=1)
        for index, (point, distance) in enumerate(zip(points, distances)):
            tied = tree.query_ball_point(
                point, float(distance) + _SHAPE_NUMERIC_TOLERANCE)
            for other_index in tied:
                pair = ((other_index, index) if reverse
                        else (index, other_index))
                pairs.add(pair)

    add_nearest(target_tree, reference_centers)
    add_nearest(reference_tree, target_centers, reverse=True)
    return pairs


def _contour_similarity(reference_rings, target_rings):
    reference_outer = reference_rings["outer"]
    target_outer = target_rings["outer"]
    if not reference_outer or not target_outer:
        return None

    def compare_each(left, right):
        scores = []
        right_contours = [
            np.ascontiguousarray(
                np.asarray(ring, dtype=np.float32).reshape(-1, 1, 2))
            for ring in right if len(ring) >= 3
        ]
        for ring in left:
            if len(ring) < 3 or not right_contours:
                continue
            contour = np.ascontiguousarray(
                np.asarray(ring, dtype=np.float32).reshape(-1, 1, 2))
            scores.append(min(
                float(cv2.matchShapes(
                    contour, other, cv2.CONTOURS_MATCH_I1, 0.))
                for other in right_contours))
        return scores

    scores = (compare_each(reference_outer, target_outer) +
              compare_each(target_outer, reference_outer))
    if not scores:
        return None
    scale = max(abs(score) for score in scores)
    if scale == 0:
        return 0.
    return float(scale * math.fsum(score / scale for score in scores) / len(scores))


def _point_to_rings_min_distance(points, rings):
    minimum = np.full(len(points), np.inf, dtype=np.float64)
    for ring in rings:
        vertices = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
        if len(vertices) < 2:
            continue
        starts = vertices
        vectors = np.roll(vertices, -1, axis=0) - starts
        lengths_squared = np.einsum("ij,ij->i", vectors, vectors)
        valid = lengths_squared > _SHAPE_NUMERIC_TOLERANCE
        starts = starts[valid]
        vectors = vectors[valid]
        lengths_squared = lengths_squared[valid]
        if not len(starts):
            continue
        for offset in range(0, len(points), 256):
            batch = points[offset:offset + 256]
            relative = batch[:, None, :] - starts[None, :, :]
            fraction = np.einsum(
                "bsi,si->bs", relative, vectors) / lengths_squared[None, :]
            fraction = np.clip(fraction, 0., 1.)
            closest = starts[None, :, :] + fraction[:, :, None] * vectors[None, :, :]
            distances = np.linalg.norm(batch[:, None, :] - closest, axis=2)
            minimum[offset:offset + len(batch)] = np.minimum(
                minimum[offset:offset + len(batch)], distances.min(axis=1))
    return minimum


def _boundary_metrics(reference_shape, target_shape):
    reference_vertices = reference_shape["vertices"]
    target_vertices = target_shape["vertices"]
    if not reference_vertices or not target_vertices:
        return None
    reference_points = np.concatenate(reference_vertices, axis=0)
    target_points = np.concatenate(target_vertices, axis=0)
    reference_to_target = _point_to_rings_min_distance(
        reference_points, target_shape["rings"]["outer"] +
        target_shape["rings"]["holes"])
    target_to_reference = _point_to_rings_min_distance(
        target_points, reference_shape["rings"]["outer"] +
        reference_shape["rings"]["holes"])
    distances = np.concatenate((reference_to_target, target_to_reference))
    if not np.isfinite(distances).all():
        return None
    return {
        "mean_px": float(np.mean(distances)),
        "p95_px": float(np.percentile(distances, 95)),
        "maximum_px": float(np.max(distances)),
    }


def _compare_shape_pair(reference_shape, target_shape, reference_degree,
                        target_degree):
    reference_centroid = np.asarray(
        reference_shape["centroid_target_edge"], dtype=np.float64)
    target_centroid = np.asarray(
        target_shape["centroid_target_edge"], dtype=np.float64)
    centroid_delta = target_centroid - reference_centroid
    centroid_distance = float(np.linalg.norm(centroid_delta))
    area_delta = target_shape["area_px2"] - reference_shape["area_px2"]
    perimeter_delta = (
        target_shape["perimeter_px"] - reference_shape["perimeter_px"])
    area_relative_delta = area_delta / max(
        reference_shape["area_px2"], _SHAPE_NUMERIC_TOLERANCE)
    perimeter_relative_delta = perimeter_delta / max(
        reference_shape["perimeter_px"], _SHAPE_NUMERIC_TOLERANCE)
    contour_score = _contour_similarity(
        reference_shape["rings"], target_shape["rings"])
    boundary = _boundary_metrics(reference_shape, target_shape)
    outer_ring_delta = (
        target_shape["outer_ring_count"] - reference_shape["outer_ring_count"])
    hole_delta = target_shape["hole_count"] - reference_shape["hole_count"]
    neighbor_count_delta = target_degree - reference_degree

    changed = []
    if abs(area_delta) > _SHAPE_NUMERIC_TOLERANCE:
        changed.append("area")
    if abs(perimeter_delta) > _SHAPE_NUMERIC_TOLERANCE:
        changed.append("perimeter")
    if centroid_distance > _SHAPE_NUMERIC_TOLERANCE:
        changed.append("centroid")
    if (contour_score is not None and
            contour_score > _SHAPE_NUMERIC_TOLERANCE):
        changed.append("contour")
    if (boundary is not None and
            boundary["maximum_px"] > _SHAPE_NUMERIC_TOLERANCE):
        changed.append("boundary")
    if outer_ring_delta or hole_delta or neighbor_count_delta:
        changed.append("topology")

    return {
        "changed_attributes": changed,
        "measurements": {
            "reference_area_px2": reference_shape["area_px2"],
            "target_area_px2": target_shape["area_px2"],
            "area_delta_px2": float(area_delta),
            "area_relative_delta": float(area_relative_delta),
            "reference_perimeter_px": reference_shape["perimeter_px"],
            "target_perimeter_px": target_shape["perimeter_px"],
            "perimeter_delta_px": float(perimeter_delta),
            "perimeter_relative_delta": float(perimeter_relative_delta),
            "reference_centroid_target_edge": (
                reference_shape["centroid_target_edge"]),
            "target_centroid_target_edge": (
                target_shape["centroid_target_edge"]),
            "centroid_delta_xy_px": centroid_delta.tolist(),
            "centroid_displacement_px": centroid_distance,
            "contour_match_shapes_i1": contour_score,
            "boundary_vertex_to_segment_distance": boundary,
            "reference_outer_ring_count": reference_shape["outer_ring_count"],
            "target_outer_ring_count": target_shape["outer_ring_count"],
            "outer_ring_count_delta": outer_ring_delta,
            "reference_hole_count": reference_shape["hole_count"],
            "target_hole_count": target_shape["hole_count"],
            "hole_count_delta": hole_delta,
            "reference_nearest_counterpart_count": reference_degree,
            "target_nearest_counterpart_count": target_degree,
            "nearest_counterpart_count_delta": neighbor_count_delta,
        },
    }


def _draw_shape_rings(mask, rings):
    canvas = mask
    for ring in rings["outer"] + rings["holes"]:
        points = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
        if len(points) >= 2:
            points = np.rint(points - .5).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [points], True, 1, 1, cv2.LINE_8)
    return canvas


def compare_geometry_shapes(geometry_result):
    """Compare nearest contour hypotheses using native geometric measurements."""
    path = geometry_result.get("path_run", {})
    coverage = geometry_result.get("coverage_mask")
    if not isinstance(coverage, np.ndarray) or coverage.dtype != np.bool_:
        raise ValueError("Geometry result must include a boolean coverage mask.")
    shape = coverage.shape
    empty_mask = np.zeros(shape, dtype=bool)
    reference_observations = geometry_result.get(
        "projected_reference_observations", [])
    target_observations = geometry_result.get("target_observations", [])
    base = {
        "source_method": "Contour_Shape_Comparison",
        "settings": {
            "pairing": (
                "union of per-observation nearest-centroid hypotheses in both "
                "directions; no distance cutoff or one-to-one assignment"),
            "area_and_perimeter": (
                "polygon outer-ring measures minus inner-ring area; boundary "
                "perimeters use closed polygon edges"),
            "contour_shape": "OpenCV CONTOURS_MATCH_I1 over outer rings",
            "boundary": (
                "symmetric vertex-to-segment distance over outer and hole rings"),
            "numeric_equality_tolerance": _SHAPE_NUMERIC_TOLERANCE,
            "minimum_change_thresholds": None,
        },
    }
    if (path.get("execution_status") != "SUCCEEDED" or
            path.get("comparison_status") not in
            ("COMPARABLE", "PARTIALLY_COMPARABLE")):
        return {
            **base,
            "path_run": {
                "execution_status": "NOT_RUN",
                "observation_status": "NOT_RUN",
                "comparison_status": "NOT_COMPARABLE",
                "candidate_status": "NOT_EVALUATED",
                "reason": "The Task 04 Geometry path did not produce comparable observations.",
                "runtime_seconds": 0.,
            },
            "pair_comparisons": [],
            "candidates": [],
            "shape_candidate_mask": empty_mask,
            "attribute_masks": {
                name: empty_mask.copy() for name in (
                    "area", "perimeter", "centroid", "contour", "boundary", "topology")
            },
        }

    started = time.perf_counter()
    reference_shapes = [
        _shape_record(item, projected_reference=True)
        for item in reference_observations
    ]
    target_shapes = [_shape_record(item) for item in target_observations]
    pairs = _nearest_shape_pairs(reference_shapes, target_shapes)
    reference_degree = {index: 0 for index in range(len(reference_shapes))}
    target_degree = {index: 0 for index in range(len(target_shapes))}
    for reference_index, target_index in pairs:
        reference_degree[reference_index] += 1
        target_degree[target_index] += 1

    comparisons = []
    candidates = []
    shape_mask = np.zeros(shape, dtype=np.uint8)
    attribute_masks = {
        name: np.zeros(shape, dtype=np.uint8)
        for name in ("area", "perimeter", "centroid", "contour", "boundary", "topology")
    }
    for reference_index, target_index in sorted(
            pairs, key=lambda pair: (
                reference_shapes[pair[0]]["evidence_id"],
                target_shapes[pair[1]]["evidence_id"])):
        reference_shape = reference_shapes[reference_index]
        target_shape = target_shapes[target_index]
        comparison = _compare_shape_pair(
            reference_shape, target_shape,
            reference_degree[reference_index], target_degree[target_index])
        comparison_record = {
            "reference_evidence_id": reference_shape["evidence_id"],
            "target_evidence_id": target_shape["evidence_id"],
            "reference_coordinate_id": reference_shape["coordinate_id"],
            "target_coordinate_id": target_shape["coordinate_id"],
            "pairing_basis": "NEAREST_CENTROID_HYPOTHESIS",
            "reference_bbox_xyxy_target_edge": reference_shape["bbox_xyxy_edge"],
            "target_bbox_xyxy_edge": target_shape["bbox_xyxy_edge"],
            **comparison,
        }
        comparisons.append(comparison_record)
        changed = comparison["changed_attributes"]
        if not changed:
            continue

        ambiguous_topology = (
            reference_degree[reference_index] > 1 or
            target_degree[target_index] > 1 or
            "topology" in changed)
        relation = (
            "POTENTIAL_SPLIT_MERGE_OR_TOPOLOGY_CHANGE"
            if ambiguous_topology else "POTENTIAL_SHAPE_CHANGE")
        candidate_id = _stable_id("geometry-shape-candidate", {
            "reference_evidence_id": reference_shape["evidence_id"],
            "target_evidence_id": target_shape["evidence_id"],
            "relation_hypothesis": relation,
            "changed_attributes": changed,
        })
        candidate = {
            "candidate_id": candidate_id,
            "source_method": base["source_method"],
            "relation_hypothesis": relation,
            "correspondence_status": (
                "AMBIGUOUS_MANY_TO_MANY" if ambiguous_topology
                else "NEAREST_SHAPE_HYPOTHESIS"),
            "status": "REVIEW",
            "reference_evidence_id": reference_shape["evidence_id"],
            "target_evidence_id": target_shape["evidence_id"],
            "reference_coordinate_id": reference_shape["coordinate_id"],
            "target_coordinate_id": target_shape["coordinate_id"],
            "reference_bbox_xyxy_target_edge": reference_shape["bbox_xyxy_edge"],
            "target_bbox_xyxy_edge": target_shape["bbox_xyxy_edge"],
            "changed_attributes": changed,
            "measurements": comparison["measurements"],
            "reason": (
                "Candidate is based on contour measurements and a nearest-centroid "
                "hypothesis; correspondence and architectural change are not confirmed."),
            "lineage": {
                "reference_source_sha256": reference_shape["source_sha256"],
                "target_source_sha256": target_shape["source_sha256"],
                "alignment_transform_id": path.get("alignment_transform_id"),
                "parent_evidence_ids": [
                    reference_shape["evidence_id"],
                    target_shape["evidence_id"],
                ],
            },
        }
        candidates.append(candidate)

        reference_rings = reference_shape["rings"]
        target_rings = target_shape["rings"]
        for name in changed:
            attribute_masks[name] = _draw_shape_rings(
                attribute_masks[name], reference_rings)
            attribute_masks[name] = _draw_shape_rings(
                attribute_masks[name], target_rings)
            shape_mask = _draw_shape_rings(shape_mask, reference_rings)
            shape_mask = _draw_shape_rings(shape_mask, target_rings)
        if "centroid" in changed:
            centers = np.rint(np.asarray([
                reference_shape["centroid_target_edge"],
                target_shape["centroid_target_edge"],
            ]) - .5).astype(np.int32)
            cv2.line(
                shape_mask.view(np.uint8),
                tuple(centers[0]), tuple(centers[1]), 1, 1, cv2.LINE_8)
            cv2.line(
                attribute_masks["centroid"].view(np.uint8),
                tuple(centers[0]), tuple(centers[1]), 1, 1, cv2.LINE_8)

    unmatched = []
    if not reference_shapes or not target_shapes:
        source_shapes = target_shapes or reference_shapes
        for item in source_shapes:
            candidate_id = _stable_id("geometry-shape-candidate", {
                "unmatched_evidence_id": item["evidence_id"],
                "relation_hypothesis": "UNPAIRED_SHAPE_OBSERVATION",
            })
            unmatched.append({
                "candidate_id": candidate_id,
                "source_method": base["source_method"],
                "relation_hypothesis": "UNPAIRED_SHAPE_OBSERVATION",
                "correspondence_status": "NO_COUNTERPART_OBSERVED",
                "status": "REVIEW",
                "reference_evidence_id": (
                    item["evidence_id"] if reference_shapes else None),
                "target_evidence_id": (
                    item["evidence_id"] if target_shapes else None),
                "changed_attributes": [],
                "measurements": None,
                "reason": (
                    "No counterpart observation exists in the other frame; this is "
                    "not sufficient to confirm an addition or deletion."),
                "lineage": {
                    "parent_evidence_ids": [item["evidence_id"]],
                },
            })
            shape_mask = _draw_shape_rings(shape_mask, item["rings"])
    candidates.extend(unmatched)
    for mask in attribute_masks.values():
        mask[~coverage] = 0
    shape_mask[~coverage] = 0

    path_run = {
        "run_id": _stable_id("geometry-shape-run", {
            "geometry_run_id": path.get("run_id"),
            "pairing": base["settings"]["pairing"],
        }),
        "source_method": base["source_method"],
        "execution_status": "SUCCEEDED",
        "observation_status": (
            "OBSERVED" if reference_shapes and target_shapes else
            "PARTIAL" if reference_shapes or target_shapes else "NO_OBSERVATION"),
        "comparison_status": path["comparison_status"],
        "candidate_status": "GENERATED" if candidates else "NONE",
        "alignment_status": path.get("alignment_status"),
        "alignment_validation_status": path.get("alignment_validation_status"),
        "alignment_transform_id": path.get("alignment_transform_id"),
        "reference_frame_id": path.get("reference_frame_id"),
        "target_frame_id": path.get("target_frame_id"),
        "reference_coordinate_id": path.get("reference_coordinate_id"),
        "target_coordinate_id": path.get("target_coordinate_id"),
        "coverage": path.get("coverage"),
        "reference_observation_count": len(reference_shapes),
        "target_observation_count": len(target_shapes),
        "pair_comparison_count": len(comparisons),
        "candidate_count": len(candidates),
        "candidate_relation_counts": {
            relation: sum(item["relation_hypothesis"] == relation
                          for item in candidates)
            for relation in sorted({
                item["relation_hypothesis"] for item in candidates})
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    return {
        **base,
        "path_run": path_run,
        "pair_comparisons": comparisons,
        "candidates": candidates,
        "shape_candidate_mask": shape_mask.astype(bool),
        "attribute_masks": {
            name: mask.astype(bool) for name, mask in attribute_masks.items()
        },
    }
