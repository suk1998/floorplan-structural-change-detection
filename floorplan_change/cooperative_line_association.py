"""Explain and reconstruct line-association candidates without confirming identity."""

import math

import numpy as np


def _segment(points):
    value = np.asarray(points, dtype=np.float64)
    if value.shape != (2, 2) or not np.isfinite(value).all():
        raise ValueError("A finite two-point segment is required")
    vector = value[1] - value[0]
    length = float(np.linalg.norm(vector))
    if length <= 0:
        raise ValueError("A segment must have positive length")
    return value, vector / length, length


def _union_length(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total, start, end = 0.0, *intervals[0]
    for left, right in intervals[1:]:
        if left <= end:
            end = max(end, right)
        else:
            total += end - start
            start, end = left, right
    return total + end - start


def reconstruct_line_association(link, native_primitives, geometry_features, *,
                                 distance_tolerance=3.0, angle_tolerance=20.0):
    """Keep the original group, derive explainable per-pair and split alternatives."""
    native_by_id = {v["observation_id"]: v for v in native_primitives}
    geometry_by_id = {v["feature_id"]: v for v in geometry_features}
    if not math.isfinite(distance_tolerance) or distance_tolerance <= 0:
        raise ValueError("Distance tolerance must be positive and finite")
    if not math.isfinite(angle_tolerance) or not 0 < angle_tolerance < 90:
        raise ValueError("Angle tolerance must be between zero and 90 degrees")
    alternatives, geometry_summaries = [], []
    native_support = {nid: [] for nid in link["native_primitive_ids"]}
    for gid in sorted(link["geometry_feature_ids"]):
        geometry, axis, geometry_length = _segment(geometry_by_id[gid]["points_comparison"])
        normal = np.array([-axis[1], axis[0]])
        support = []
        for nid in sorted(link["native_primitive_ids"]):
            native = native_by_id[nid]
            native_points, native_axis, native_length = _segment(native["comparison_clipped_segments"][0])
            angle = math.degrees(math.acos(float(np.clip(abs(np.dot(axis, native_axis)), 0, 1))))
            relative = native_points - geometry[0]
            along = relative @ axis
            start, end = max(0.0, float(along.min())), min(geometry_length, float(along.max()))
            overlap = max(0.0, end - start)
            # Compare at the overlapping longitudinal interval, not at a distant endpoint.
            if overlap:
                projections = relative @ normal
                alpha = ((start + end) / 2 - float(along[0])) / (float(along[1] - along[0]))
                offset = abs(float(projections[0] + alpha * (projections[1] - projections[0])))
            else:
                offset = float(abs((native_points.mean(axis=0) - geometry[0]) @ normal))
            compatible = angle <= angle_tolerance and offset <= distance_tolerance and overlap > 0
            if compatible:
                support.append((start, end, nid))
                native_along = (geometry - native_points[0]) @ native_axis
                native_start = max(0.0, float(native_along.min()))
                native_end = min(native_length, float(native_along.max()))
                if native_end > native_start:
                    native_support[nid].append((native_start, native_end, gid))
            alternatives.append({
                "native_primitive_id": nid, "geometry_feature_id": gid,
                "direction_difference_degrees": angle, "perpendicular_offset_px": offset,
                "projected_overlap_px": overlap, "geometry_length_px": geometry_length,
                "native_length_px": native_length,
                "geometry_interval_px": [start, end] if overlap else None,
                "geometric_relation": "COINCIDENT_SUPPORT_CANDIDATE" if compatible else "UNRESOLVED_ALTERNATIVE",
                "reason_codes": (["ANGLE_EXCEEDS_EXPERIMENTAL_TOLERANCE"] if angle > angle_tolerance else []) +
                                (["OFFSET_EXCEEDS_EXPERIMENTAL_TOLERANCE"] if offset > distance_tolerance else []) +
                                (["NO_PROJECTED_OVERLAP"] if overlap <= 0 else []),
                "interpretation": "GEOMETRY_ONLY_NOT_IDENTITY_OR_VISIBILITY",
            })
        intervals = [(a, b) for a, b, _ in support]
        coverage = _union_length(intervals) / geometry_length
        overlap_between = sum(b - a for a, b in intervals) - _union_length(intervals)
        # A disjoint set can explain a split; overlapping supports remain competitors.
        split_candidate = len(support) > 1 and coverage >= 0.5 and overlap_between <= 1e-6
        geometry_summaries.append({
            "geometry_feature_id": gid,
            "compatible_native_primitive_ids": [nid for _, _, nid in support],
            "geometry_coverage_fraction": coverage,
            "overlapping_support_length_px": max(0.0, overlap_between),
            "arrangement": ("SPLIT_SUPPORT_CANDIDATE" if split_candidate else
                            "COMPETING_OR_OVERLAPPING_SUPPORT" if len(support) > 1 else
                            "SINGLE_SUPPORT_CANDIDATE" if support else "NO_COMPATIBLE_SUPPORT"),
            "interpretation": "EXPERIMENTAL_GEOMETRY_NOT_VERIFIED_IDENTITY",
        })
    native_summaries = []
    for nid in sorted(link["native_primitive_ids"]):
        _, _, native_length = _segment(native_by_id[nid]["comparison_clipped_segments"][0])
        support = native_support[nid]
        intervals = [(a, b) for a, b, _ in support]
        covered = _union_length(intervals)
        coverage = covered / native_length
        overlap_between = sum(b - a for a, b in intervals) - covered
        split_candidate = len(support) > 1 and coverage >= 0.5 and overlap_between <= 1e-6
        native_summaries.append({
            "native_primitive_id": nid,
            "compatible_geometry_feature_ids": [gid for _, _, gid in support],
            "native_coverage_fraction": coverage,
            "overlapping_support_length_px": max(0.0, overlap_between),
            "arrangement": ("SPLIT_SUPPORT_CANDIDATE" if split_candidate else
                            "COMPETING_OR_OVERLAPPING_SUPPORT" if len(support) > 1 else
                            "SINGLE_SUPPORT_CANDIDATE" if support else "NO_COMPATIBLE_SUPPORT"),
            "interpretation": "EXPERIMENTAL_GEOMETRY_NOT_VERIFIED_IDENTITY",
        })
    return {"pair_alternatives": alternatives, "geometry_summaries": geometry_summaries,
            "native_summaries": native_summaries,
            "parameters": {"distance_tolerance_px": distance_tolerance,
                           "angle_tolerance_degrees": angle_tolerance,
                           "split_minimum_coverage": 0.5},
            "status": "REVIEW",
            "limitations": ["THRESHOLDS_UNVALIDATED", "PDF_VISIBILITY_UNVERIFIED",
                            "EXISTING_COMPONENT_ONLY", "ALTERNATIVES_NOT_EXCLUDED"]}
