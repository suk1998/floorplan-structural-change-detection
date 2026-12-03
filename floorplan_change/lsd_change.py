"""Experimental, independent LSD segment observations and pair candidates."""
from dataclasses import dataclass
import hashlib
import json
import math
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .contracts import AlignmentResult
from .coordinates import transform_mask, transform_points


@dataclass(frozen=True)
class LSDSettings:
    refinement: int = cv2.LSD_REFINE_STD
    alignment_tolerance_px: float = 3.0
    movement_search_ratio: float = 0.05

    def __post_init__(self):
        if self.refinement not in (
                cv2.LSD_REFINE_NONE, cv2.LSD_REFINE_STD, cv2.LSD_REFINE_ADV):
            raise ValueError("Unknown LSD refinement mode.")
        if (not math.isfinite(self.alignment_tolerance_px) or
                self.alignment_tolerance_px <= 0):
            raise ValueError("alignment_tolerance_px must be positive and finite.")
        if (not math.isfinite(self.movement_search_ratio) or
                self.movement_search_ratio <= 0):
            raise ValueError("movement_search_ratio must be positive and finite.")


def _stable_id(prefix, payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return prefix + ":" + hashlib.sha256(encoded).hexdigest()[:16]


def _as_gray(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("LSD input must be a uint8 image.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError("LSD input must be a grayscale or BGR image.")


def extract_lsd_observations(image, role, frame_id, coordinate_id, source_sha256,
                             settings=None):
    """Extract all LSD segments without a fixed length or direction filter."""
    if role not in ("REFERENCE", "TARGET"):
        raise ValueError("role must be REFERENCE or TARGET.")
    if not frame_id or not coordinate_id or not source_sha256:
        raise ValueError("Frame, coordinate, and source identifiers are required.")
    settings = settings or LSDSettings()
    gray = _as_gray(image)
    detector = cv2.createLineSegmentDetector(settings.refinement)
    lines, widths, precisions, nfas = detector.detect(gray)
    if lines is None:
        return []

    widths = np.asarray(widths).reshape(-1) if widths is not None else np.full(len(lines), np.nan)
    precisions = (np.asarray(precisions).reshape(-1)
                  if precisions is not None else np.full(len(lines), np.nan))
    nfas = np.asarray(nfas).reshape(-1) if nfas is not None else np.full(len(lines), np.nan)
    observations = []
    for index, (line, width, precision, nfa) in enumerate(
            zip(lines.reshape(-1, 4), widths, precisions, nfas)):
        points_center = np.asarray(line, dtype=np.float64).reshape(2, 2)
        if not np.isfinite(points_center).all():
            continue
        points_edge = points_center + 0.5
        delta = points_edge[1] - points_edge[0]
        length = float(np.linalg.norm(delta))
        angle = math.degrees(math.atan2(float(delta[1]), float(delta[0]))) % 180.
        evidence_id = f"lsd:{role.lower()}:{index:06d}"
        observations.append({
            "evidence_id": evidence_id,
            "source_method": "OpenCV_LSD",
            "detector_version": cv2.__version__,
            "role": role,
            "frame_id": frame_id,
            "coordinate_id": coordinate_id,
            "geometry_type": "LINE_SEGMENT",
            "points_opencv_center": points_center.tolist(),
            "points_native_edge": points_edge.tolist(),
            "length_native_px": length,
            "direction_degrees_mod_180": angle,
            "measurements": {
                "detector_support_width_px": (
                    float(width) if np.isfinite(width) else None),
                "detector_precision_px": (
                    float(precision) if np.isfinite(precision) else None),
                "detector_nfa": float(nfa) if np.isfinite(nfa) else None,
            },
            "score_semantics": {
                "detector_support_width_px": "LSD detector output; not physical line thickness",
                "detector_precision_px": "LSD detector output; not a calibrated confidence",
                "detector_nfa": "LSD detector output; not comparable across algorithms",
            },
            "lineage": {
                "source_sha256": source_sha256,
                "detector": "OpenCV createLineSegmentDetector",
                "refinement": settings.refinement,
            },
        })
    return observations


def _clip_segment_to_mask(points, mask):
    """Return sampled in-mask line pieces in Pixel Edge coordinates."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        return []
    length = float(np.linalg.norm(points[1] - points[0]))
    steps = max(1, int(math.ceil(length * 2.)))
    parameters = np.linspace(0., 1., steps + 1)
    samples = points[0] + parameters[:, None] * (points[1] - points[0])
    pixels = np.floor(samples).astype(np.int64)
    in_bounds = ((pixels[:, 0] >= 0) & (pixels[:, 0] < mask.shape[1]) &
                 (pixels[:, 1] >= 0) & (pixels[:, 1] < mask.shape[0]))
    inside = np.zeros(len(samples), dtype=bool)
    valid = np.flatnonzero(in_bounds)
    inside[valid] = mask[pixels[valid, 1], pixels[valid, 0]]
    transitions = np.diff(np.r_[False, inside, False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1) - 1
    pieces = []
    for start, end in zip(starts, ends):
        if end <= start:
            continue
        piece = np.asarray([samples[start], samples[end]], dtype=np.float64)
        if np.linalg.norm(piece[1] - piece[0]) > 0:
            pieces.append(piece)
    return pieces


def _angle_difference_degrees(left, right):
    difference = abs(left - right) % 180.
    return min(difference, 180. - difference)


def _fragment_metrics(reference, target, movement_radius):
    a = np.asarray(reference["points_target_edge"], dtype=np.float64)
    b = np.asarray(target["points_target_edge"], dtype=np.float64)
    la = max(float(reference["length_px"]), 1e-9)
    lb = max(float(target["length_px"]), 1e-9)
    center_a, center_b = a.mean(axis=0), b.mean(axis=0)
    center_distance = float(np.linalg.norm(center_a - center_b))
    angle_delta = _angle_difference_degrees(
        reference["direction_degrees_mod_180"],
        target["direction_degrees_mod_180"])
    direct = max(float(np.linalg.norm(a[0] - b[0])),
                 float(np.linalg.norm(a[1] - b[1])))
    reverse = max(float(np.linalg.norm(a[0] - b[1])),
                  float(np.linalg.norm(a[1] - b[0])))
    endpoint_distance = min(direct, reverse)
    length_delta = abs(la - lb)
    ratio_difference = abs(math.log(la / lb))
    cost = (center_distance / movement_radius +
            angle_delta / 180. + ratio_difference)
    return {
        "center_displacement_px": center_distance,
        "endpoint_displacement_px": endpoint_distance,
        "length_delta_px": length_delta,
        "direction_delta_degrees": angle_delta,
        "length_ratio_log_delta": ratio_difference,
        "association_cost": cost,
        "association_cost_semantics": (
            "unweighted sum of normalized center displacement, orientation difference, "
            "and log length ratio; ranking only, not confidence"),
    }


def _candidate_id(kind, reference_ids, target_ids):
    return _stable_id("lsd-candidate", {
        "kind": kind,
        "reference_ids": sorted(reference_ids),
        "target_ids": sorted(target_ids),
    })


def _build_candidate(kind, status, reference_fragments, target_fragments,
                     metrics=None, reason=None):
    reference_ids = sorted({item["evidence_id"] for item in reference_fragments})
    target_ids = sorted({item["evidence_id"] for item in target_fragments})
    target_geometry = []
    for item in reference_fragments:
        target_geometry.append({
            "evidence_id": item["evidence_id"],
            "role": "REFERENCE_PROJECTED",
            "points_target_edge": item["points_target_edge"],
        })
    for item in target_fragments:
        target_geometry.append({
            "evidence_id": item["evidence_id"],
            "role": "TARGET_OBSERVED",
            "points_target_edge": item["points_target_edge"],
        })
    return {
        "candidate_id": _candidate_id(kind, reference_ids, target_ids),
        "source_method": "OpenCV_LSD",
        "relation_hypothesis": kind,
        "status": status,
        "reference_observation_ids": reference_ids,
        "target_observation_ids": target_ids,
        "geometry_coordinate_id": (
            target_fragments[0]["coordinate_id"] if target_fragments
            else reference_fragments[0]["coordinate_id"]),
        "geometry_target_native": target_geometry,
        "measurements": metrics or {},
        "reason": reason,
        "lineage": {
            "parent_evidence_ids": sorted(set(reference_ids + target_ids)),
            "alignment_transform_id": (
                reference_fragments[0].get("transform_id")
                if reference_fragments else None),
        },
    }


def _best_choices(scores):
    choices = {}
    for key, values in scores.items():
        if not values:
            choices[key] = []
            continue
        best = min(value[0] for value in values)
        choices[key] = sorted(value[1] for value in values if abs(value[0] - best) <= 1e-12)
    return choices


def pair_lsd_fragments(reference_fragments, target_fragments, roi_area,
                       settings=None, transform_id=None):
    """Associate nearby segments, preserving uncertain and split/merge cases."""
    settings = settings or LSDSettings()
    if roi_area <= 0:
        raise ValueError("roi_area must be positive.")
    if not reference_fragments and not target_fragments:
        return [], []

    movement_radius = max(
        settings.alignment_tolerance_px,
        settings.movement_search_ratio * math.sqrt(float(roi_area)))
    target_anchors = []
    anchor_fragment_ids = []
    for index, fragment in enumerate(target_fragments):
        points = np.asarray(fragment["points_target_edge"], dtype=np.float64)
        target_anchors.extend((points[0], points.mean(axis=0), points[1]))
        anchor_fragment_ids.extend((index, index, index))

    pair_anchor_distance = {}
    if target_anchors:
        tree = cKDTree(np.asarray(target_anchors, dtype=np.float64))
        for ref_index, fragment in enumerate(reference_fragments):
            points = np.asarray(fragment["points_target_edge"], dtype=np.float64)
            for anchor in (points[0], points.mean(axis=0), points[1]):
                neighbors = tree.query_ball_point(anchor, movement_radius)
                for anchor_index in neighbors:
                    target_index = anchor_fragment_ids[anchor_index]
                    distance = float(np.linalg.norm(anchor - target_anchors[anchor_index]))
                    key = (ref_index, target_index)
                    pair_anchor_distance[key] = min(
                        distance, pair_anchor_distance.get(key, float("inf")))

    ref_scores = {index: [] for index in range(len(reference_fragments))}
    target_scores = {index: [] for index in range(len(target_fragments))}
    pair_metrics = {}
    for (ref_index, target_index), anchor_distance in sorted(pair_anchor_distance.items()):
        metrics = _fragment_metrics(
            reference_fragments[ref_index], target_fragments[target_index], movement_radius)
        metrics["nearest_anchor_distance_px"] = anchor_distance
        pair_metrics[(ref_index, target_index)] = metrics
        score = metrics["association_cost"]
        ref_scores[ref_index].append((score, target_index))
        target_scores[target_index].append((score, ref_index))

    ref_best = _best_choices(ref_scores)
    target_best = _best_choices(target_scores)
    adjacency = {}
    for ref_index, targets in ref_best.items():
        for target_index in targets:
            adjacency.setdefault(("r", ref_index), set()).add(("t", target_index))
            adjacency.setdefault(("t", target_index), set()).add(("r", ref_index))
    for target_index, references in target_best.items():
        for ref_index in references:
            adjacency.setdefault(("r", ref_index), set()).add(("t", target_index))
            adjacency.setdefault(("t", target_index), set()).add(("r", ref_index))

    components = []
    visited = set()
    for start in sorted(adjacency, key=lambda value: (value[0], value[1])):
        if start in visited:
            continue
        stack, component = [start], set()
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component.add(node)
            stack.extend(adjacency.get(node, ()))
        visited.update(component)
        components.append(component)

    candidates, associations = [], []
    paired_reference, paired_target = set(), set()
    for component in components:
        reference_indices = sorted(index for side, index in component if side == "r")
        target_indices = sorted(index for side, index in component if side == "t")
        ref_items = [reference_fragments[index] for index in reference_indices]
        target_items = [target_fragments[index] for index in target_indices]
        paired_reference.update(reference_indices)
        paired_target.update(target_indices)
        if len(reference_indices) != 1 or len(target_indices) != 1:
            candidates.append(_build_candidate(
                "SPLIT_MERGE_OR_ASSOCIATION_AMBIGUOUS", "REVIEW",
                ref_items, target_items,
                {"reference_fragment_count": len(reference_indices),
                 "target_fragment_count": len(target_indices)},
                "One-to-many or many-to-one nearest association; not classified as add/remove."))
            associations.append({
                "status": "AMBIGUOUS",
                "reference_observation_ids": sorted(
                    {item["evidence_id"] for item in ref_items}),
                "target_observation_ids": sorted(
                    {item["evidence_id"] for item in target_items}),
            })
            continue

        ref_index, target_index = reference_indices[0], target_indices[0]
        metrics = pair_metrics[(ref_index, target_index)]
        mutual = (ref_best[ref_index] == [target_index] and
                  target_best[target_index] == [ref_index])
        if not mutual:
            candidates.append(_build_candidate(
                "AMBIGUOUS_ASSOCIATION", "REVIEW", ref_items, target_items, metrics,
                "Nearest association is not mutual; preserve without asserting a change type."))
            associations.append({
                "status": "AMBIGUOUS",
                "reference_observation_ids": [ref_items[0]["evidence_id"]],
                "target_observation_ids": [target_items[0]["evidence_id"]],
                "measurements": metrics,
            })
            continue

        reference = ref_items[0]
        target = target_items[0]
        ref_length = reference["length_px"]
        target_length = target["length_px"]
        angle_delta = metrics["direction_delta_degrees"]
        shortest_length = min(ref_length, target_length)
        rotation_endpoint_delta = shortest_length * math.sin(math.radians(angle_delta) / 2.)
        metrics = {
            **metrics,
            "rotation_endpoint_displacement_px": rotation_endpoint_delta,
            "length_delta_px": abs(ref_length - target_length),
        }
        changed_types = []
        tolerance = settings.alignment_tolerance_px
        if metrics["center_displacement_px"] > tolerance:
            changed_types.append("MOVED")
        if metrics["length_delta_px"] > tolerance:
            changed_types.append("LENGTH_CHANGED")
        if rotation_endpoint_delta > tolerance:
            changed_types.append("DIRECTION_CHANGED")
        associations.append({
            "status": "CHANGE_CANDIDATE" if changed_types else "UNCHANGED_WITHIN_TOLERANCE",
            "reference_observation_ids": [reference["evidence_id"]],
            "target_observation_ids": [target["evidence_id"]],
            "measurements": metrics,
        })
        if changed_types:
            candidates.append(_build_candidate(
                "+".join(changed_types), "REVIEW",
                [reference], [target], metrics,
                "Geometric difference exceeds the Stage 05 alignment tolerance; not GT-confirmed."))

    for index, fragment in enumerate(reference_fragments):
        if index not in paired_reference:
            candidates.append(_build_candidate(
                "REMOVED_CANDIDATE", "REVIEW", [fragment], [],
                {"movement_search_radius_px": movement_radius},
                "No target segment association within the scale-relative search radius."))
    for index, fragment in enumerate(target_fragments):
        if index not in paired_target:
            candidates.append(_build_candidate(
                "ADDED_CANDIDATE", "REVIEW", [], [fragment],
                {"movement_search_radius_px": movement_radius},
                "No reference segment association within the scale-relative search radius."))

    candidates.sort(key=lambda item: item["candidate_id"])
    associations.sort(key=lambda item: (
        item["reference_observation_ids"], item["target_observation_ids"], item["status"]))
    if transform_id:
        for item in candidates:
            item["lineage"]["alignment_transform_id"] = transform_id
    return candidates, associations


def _fragments_for_role(observations, role, transform, coverage_mask, target_coordinate_id):
    fragments = []
    for observation in observations:
        native_points = np.asarray(observation["points_native_edge"], dtype=np.float64)
        if role == "REFERENCE":
            projected = transform_points(
                native_points, transform, source=transform.source,
                destination=transform.destination)
            observation["projected_location"] = {
                "location_type": "PROJECTED",
                "coordinate_id": target_coordinate_id,
                "points_target_edge": projected.tolist(),
                "transform_id": transform.transform_id,
            }
        else:
            projected = native_points
            observation["projected_location"] = {
                "location_type": "OBSERVED",
                "coordinate_id": target_coordinate_id,
                "points_target_edge": projected.tolist(),
                "transform_id": None,
            }
        pieces = _clip_segment_to_mask(projected, coverage_mask)
        for piece_index, piece in enumerate(pieces):
            delta = piece[1] - piece[0]
            length = float(np.linalg.norm(delta))
            fragments.append({
                "evidence_id": observation["evidence_id"],
                "fragment_index": piece_index,
                "role": role,
                "coordinate_id": target_coordinate_id,
                "points_target_edge": piece.tolist(),
                "length_px": length,
                "direction_degrees_mod_180": (
                    math.degrees(math.atan2(float(delta[1]), float(delta[0]))) % 180.),
                "transform_id": transform.transform_id if role == "REFERENCE" else None,
            })
    return fragments


def _mask_sha256(mask):
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def run_lsd_comparison(reference_frame, target_frame, alignment, settings=None):
    """Run independent LSD observations and pair candidates inside the Target ROI."""
    settings = settings or LSDSettings()
    started = time.perf_counter()
    base = {
        "source_method": "OpenCV_LSD",
        "settings": {
            "refinement": settings.refinement,
            "alignment_tolerance_px": settings.alignment_tolerance_px,
            "movement_search_ratio": settings.movement_search_ratio,
            "minimum_segment_length_px": None,
            "direction_filter": None,
        },
    }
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
            "reference_fragments": [],
            "target_fragments": [],
            "candidates": [],
            "associations": [],
            "coverage_mask": np.zeros(target_frame.image.shape[:2], dtype=bool),
        }

    reference_image = reference_frame.image
    target_image = target_frame.image
    transform = alignment.reference_to_target
    if (reference_frame.frame_id != alignment.reference_frame_id or
            target_frame.frame_id != alignment.target_frame_id or
            reference_frame.native_coordinate != transform.source or
            target_frame.native_coordinate != transform.destination or
            alignment.comparison_coordinate_id != target_frame.native_coordinate.coordinate_id):
        raise ValueError("Frame and Stage 05 transform contracts do not match.")

    reference_full = np.ones(reference_image.shape[:2], dtype=bool)
    projected_support = transform_mask(
        reference_full, transform, source=transform.source, destination=transform.destination)
    coverage_mask = alignment.requested_mask & projected_support
    requested_count = int(np.count_nonzero(alignment.requested_mask))
    covered_count = int(np.count_nonzero(coverage_mask))
    if not requested_count or not covered_count:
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
                    "valid_pair_pixels": covered_count,
                    "ratio": 0. if not requested_count else covered_count / requested_count,
                    "mask_sha256": _mask_sha256(coverage_mask),
                    "used_raster_comparable_mask": False,
                },
                "runtime_seconds": time.perf_counter() - started,
            },
            "reference_observations": [],
            "target_observations": [],
            "reference_fragments": [],
            "target_fragments": [],
            "candidates": [],
            "associations": [],
            "coverage_mask": coverage_mask,
        }

    run_id = _stable_id("lsd-run", {
        "reference_sha256": reference_frame.source_sha256,
        "target_sha256": target_frame.source_sha256,
        "reference_frame_id": reference_frame.frame_id,
        "target_frame_id": target_frame.frame_id,
        "transform_id": transform.transform_id,
        "settings": base["settings"],
    })
    reference_observations = extract_lsd_observations(
        reference_image, "REFERENCE", reference_frame.frame_id,
        reference_frame.native_coordinate.coordinate_id,
        reference_frame.source_sha256, settings)
    target_observations = extract_lsd_observations(
        target_image, "TARGET", target_frame.frame_id,
        target_frame.native_coordinate.coordinate_id,
        target_frame.source_sha256, settings)
    reference_fragments = _fragments_for_role(
        reference_observations, "REFERENCE", transform, coverage_mask,
        target_frame.native_coordinate.coordinate_id)
    target_fragments = _fragments_for_role(
        target_observations, "TARGET", transform, coverage_mask,
        target_frame.native_coordinate.coordinate_id)
    reference_fragment_ids = {
        fragment["evidence_id"] for fragment in reference_fragments}
    target_fragment_ids = {
        fragment["evidence_id"] for fragment in target_fragments}
    reference_observations = [
        item for item in reference_observations
        if item["evidence_id"] in reference_fragment_ids]
    target_observations = [
        item for item in target_observations
        if item["evidence_id"] in target_fragment_ids]

    candidates, associations = pair_lsd_fragments(
        reference_fragments, target_fragments, covered_count, settings,
        transform.transform_id)
    if covered_count == requested_count:
        comparison_status = "COMPARABLE"
    else:
        comparison_status = "PARTIALLY_COMPARABLE"
    if reference_observations and target_observations:
        observation_status = "OBSERVED"
    elif reference_observations or target_observations:
        observation_status = "PARTIAL"
    else:
        observation_status = "NO_OBSERVATION"
    path_run = {
        "run_id": run_id,
        "source_method": "OpenCV_LSD",
        "execution_status": "SUCCEEDED",
        "observation_status": observation_status,
        "reference_observation_status": (
            "OBSERVED" if reference_observations else "NO_OBSERVATION"),
        "target_observation_status": (
            "OBSERVED" if target_observations else "NO_OBSERVATION"),
        "comparison_status": comparison_status,
        "candidate_status": "GENERATED" if candidates else "NONE",
        "reference_frame_id": reference_frame.frame_id,
        "target_frame_id": target_frame.frame_id,
        "reference_coordinate_id": reference_frame.native_coordinate.coordinate_id,
        "target_coordinate_id": target_frame.native_coordinate.coordinate_id,
        "alignment_status": alignment.status,
        "alignment_validation_status": alignment.validation_status,
        "alignment_transform_id": transform.transform_id,
        "coverage": {
            "requested_pixels": requested_count,
            "valid_pair_pixels": covered_count,
            "ratio": covered_count / requested_count,
            "mask_sha256": _mask_sha256(coverage_mask),
            "used_raster_comparable_mask": False,
        },
        "reference_observation_count": len(reference_observations),
        "target_observation_count": len(target_observations),
        "reference_fragment_count": len(reference_fragments),
        "target_fragment_count": len(target_fragments),
        "candidate_count": len(candidates),
        "association_count": len(associations),
        "runtime_seconds": time.perf_counter() - started,
    }
    return {
        **base,
        "path_run": path_run,
        "reference_observations": reference_observations,
        "target_observations": target_observations,
        "reference_fragments": reference_fragments,
        "target_fragments": target_fragments,
        "candidates": candidates,
        "associations": associations,
        "coverage_mask": coverage_mask,
    }
