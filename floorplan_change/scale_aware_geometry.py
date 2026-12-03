"""Experiments on frozen arc/leaf hypotheses, not a new detector or object classifier."""

import math
from typing import Any

import numpy as np

from floorplan_change.composite_geometry import RULE as COMPOSITE_RULE
from floorplan_change.composite_geometry import geometry_points, leaf_view


TAUS = tuple(10**(-3+k/2) for k in range(7))
RULE = {
    "version": "composite_geometric_discrimination/1.1",
    "input_version": "composite_geometric_pattern_analysis/1",
    "absolute_tolerance_native_px": COMPOSITE_RULE["contact_tolerance_native_px"],
    "tau_grid": list(TAUS),
    "tau_basis": "LOG_UNIFORM_HALF_DECADE_0.1_PERCENT_TO_100_PERCENT_NOT_FITTED",
    "display_tau": TAUS[3],
    "numerical_epsilon_pdf_pt": COMPOSITE_RULE["numerical_epsilon_pdf_pt"],
    "floating_point_safety_factor": 64,
    "experiments": {
        "A": "FROZEN_ABSOLUTE_SEGMENT_CONTACT",
        "B": "RELATIVE_SEGMENT_CONTACT",
        "C": "MIN_ABSOLUTE_RELATIVE_SEGMENT_CONTACT_ON_A_SELECTED_INPUT",
        "D": "A_AND_JOINT_ABSOLUTE_ENDPOINT_CORRESPONDENCE",
        "E": "B_AND_JOINT_RELATIVE_ENDPOINT_CORRESPONDENCE",
        "F": "E_WITH_REDUNDANT_TRIANGLE_AND_RADIAL_ANGLE_NECESSARY_CONDITIONS_NO_NEW_CUTOFF",
    },
    "support_axis": "MISSING_FRAME_PRESERVED_AS_PARTIAL_SUPPORT_NOT_A_REJECTION",
    "fitting_error_policy": "OBSERVED_RESIDUAL_NOT_CENTER_OR_ENDPOINT_CONFIDENCE_BOUND",
    "plot_correspondence": "SINGLE_MINIMAX_ENDPOINT_MAPPING_TIES_BY_MAPPING_ID_ALL_FOUR_PRESERVED",
    "operating_threshold": None,
    "weighted_score": None,
    "grounded_object_id": None,
}


def experiments() -> list[tuple[str, str, float | None]]:
    return [("A", "A", None), ("D", "D", None)]+[
        (f"{letter}{i}", letter, tau) for i, tau in enumerate(TAUS) for letter in "BCEF"]


def numerical_epsilon(points: np.ndarray, render_scale: float) -> float:
    if not math.isfinite(render_scale) or render_scale <= 0 or not np.isfinite(points).all():
        raise ValueError("Finite coordinates and a positive Native/PDF scale are required.")
    return max(RULE["numerical_epsilon_pdf_pt"]*render_scale,
               64*np.finfo(float).eps*max(1., float(np.max(np.abs(points)))))


def threshold_state(distances: list[float], tolerance: float, epsilon: float) -> str:
    if not all(math.isfinite(x) and x >= 0 for x in [*distances, tolerance, epsilon]) or epsilon <= 0:
        raise ValueError("Contact tests require finite nonnegative distances and positive resolution.")
    if tolerance <= epsilon:
        return "NUMERICALLY_UNRESOLVED"
    if any(d > tolerance+epsilon for d in distances):
        return "RELATION_INCONSISTENT"
    if any(abs(d-tolerance) <= epsilon for d in distances):
        return "NUMERICALLY_UNRESOLVED"
    return "RETAINED"


def joint_correspondences(arc: dict[str, Any], leaf: dict[str, Any],
                          boundary_side: int | None = None,
                          render_scale: float = 1.) -> dict[str, Any]:
    p = arc["native"]["parameters"]
    radius = float(p["radius"])
    points = geometry_points(leaf_view(leaf, boundary_side))
    center = np.asarray(p["center"], dtype=float)
    ends = geometry_points(arc)
    epsilon = numerical_epsilon(np.vstack([points, center, ends]), render_scale)
    length = float(np.linalg.norm(points[1]-points[0]))
    if not math.isfinite(radius) or radius <= epsilon or length <= epsilon:
        return {"status": "NUMERICALLY_UNRESOLVED", "reason": "RADIUS_OR_LEAF_BELOW_NUMERICAL_RESOLUTION",
                "epsilon_native": epsilon, "correspondences": [], "plot_mapping_id": None}
    records = []
    for pivot_index in range(2):
        pivot, distal = points[pivot_index], points[1-pivot_index]
        direction = distal-pivot
        for end_index, end in enumerate(ends):
            radial = end-center
            pivot_distance = float(np.linalg.norm(pivot-center))
            distal_distance = float(np.linalg.norm(distal-end))
            cross = float(direction[0]*radial[1]-direction[1]*radial[0])
            angle = math.degrees(math.atan2(abs(cross), float(direction@radial)))
            signed_sine = cross/(length*float(np.linalg.norm(radial)))
            summed_error = (pivot_distance+distal_distance)/radius
            angle_bound = math.degrees(math.asin(summed_error)) if summed_error < 1 else 180.
            length_error = abs(length/radius-1)
            slack = 8*epsilon/radius
            angular_slack = math.degrees(math.asin(min(1., slack)))
            records.append({
                "mapping_id": f"p{pivot_index}-a{end_index}", "pivot_endpoint_index": pivot_index,
                "distal_endpoint_index": 1-pivot_index, "arc_endpoint_index": end_index,
                "pivot_distance_native": pivot_distance, "distal_distance_native": distal_distance,
                "pivot_error": pivot_distance/radius, "distal_error": distal_distance/radius,
                "length_ratio": length/radius, "length_error": length_error,
                "radial_angle_error_degrees": angle, "signed_radial_sine": signed_sine,
                "joint_required_tau": max(pivot_distance, distal_distance)/radius,
                "necessary_length_bound": summed_error, "necessary_angle_bound_degrees": angle_bound,
                "necessary_conditions_consistent": bool(
                    length_error <= summed_error+slack and angle <= angle_bound+angular_slack),
            })
    best = min(records, key=lambda x: (x["joint_required_tau"], x["mapping_id"]))
    projection = float((center-points[0])@(points[1]-points[0])/length**2)
    return {
        "status": "EVALUATED", "epsilon_native": epsilon, "radius_native": radius,
        "leaf_length_native": length, "center_projection_fraction": projection,
        "center_projects_strictly_inside_leaf": bool(epsilon/length < projection < 1-epsilon/length),
        "correspondences": records, "plot_mapping_id": best["mapping_id"],
        "independent_minimum_required_tau_invalid_correspondence": max(
            min(x["pivot_error"] for x in records), min(x["distal_error"] for x in records)),
    }


def _joint_state(joint: dict[str, Any], tolerance: float) -> dict[str, Any]:
    if joint["status"] != "EVALUATED":
        return {"status": "NUMERICALLY_UNRESOLVED", "valid_mapping_ids": [], "boundary_mapping_ids": []}
    valid, boundary = [], []
    for record in joint["correspondences"]:
        state = threshold_state([record["pivot_distance_native"], record["distal_distance_native"]],
                                tolerance, joint["epsilon_native"])
        if state == "RETAINED":
            valid.append(record["mapping_id"])
        elif state == "NUMERICALLY_UNRESOLVED":
            boundary.append(record["mapping_id"])
    state = ("MULTIPLE_ALTERNATIVES" if len(valid) > 1 else "RETAINED" if valid else
             "NUMERICALLY_UNRESOLVED" if boundary else "RELATION_INCONSISTENT")
    return {"status": state, "valid_mapping_ids": valid, "boundary_mapping_ids": boundary}


def analyze_pair(arc: dict[str, Any], leaf: dict[str, Any], feature: dict[str, Any],
                 boundary_side: int | None, render_scale: float) -> dict[str, Any]:
    joint = joint_correspondences(arc, leaf, boundary_side, render_scale)
    radius = float(arc["native"]["parameters"]["radius"])
    distances = [feature["center_to_leaf_geometry_over_radius"]*radius,
                 feature["arc_endpoint_to_leaf_geometry_over_radius"]*radius]
    absolute = RULE["absolute_tolerance_native_px"]
    epsilon = joint["epsilon_native"]
    if not all(math.isfinite(x) and x >= 0 for x in distances) or max(distances) > absolute+epsilon:
        raise ValueError("Saved hypothesis violates the frozen absolute segment-contact baseline.")
    errors = arc["native"]["errors"]
    maximum_residual = errors.get("max_radial_deviation")
    results = {}
    for key, letter, tau in experiments():
        tolerance = absolute if tau is None else tau*radius
        if letter == "C":
            tolerance = min(absolute, tolerance)
        if letter == "A":
            result = {"status": "RETAINED", "valid_mapping_ids": [], "boundary_mapping_ids": [],
                      "reason": "FROZEN_BASELINE_NOT_ENDPOINT_MATCH"}
        elif joint["status"] != "EVALUATED":
            result = {"status": "NUMERICALLY_UNRESOLVED", "valid_mapping_ids": [], "boundary_mapping_ids": [],
                      "reason": joint["reason"]}
        elif letter in "BC":
            result = {"status": threshold_state(distances, tolerance, epsilon),
                      "valid_mapping_ids": [], "boundary_mapping_ids": [],
                      "reason": "SEGMENT_INTERIOR_CONTACT_NOT_ENDPOINT_CORRESPONDENCE"}
            if letter == "C":
                result = dict(results[f"B{key[1:]}"])
                result["reason"] = "B_AND_FROZEN_A_IDENTICAL_ON_BASELINE_SELECTED_INPUT"
        else:
            result = _joint_state(joint, tolerance)
            result["reason"] = "ONE_MAPPING_MUST_SATISFY_BOTH_ENDPOINT_TESTS"
            if letter in "EF":
                contact = results[f"B{key[1:]}"]["status"]
                if contact == "RELATION_INCONSISTENT":
                    result["status"] = contact
                    result["valid_mapping_ids"] = []
                elif contact == "NUMERICALLY_UNRESOLVED" and result["status"] != "RELATION_INCONSISTENT":
                    result["status"] = contact
                    result["valid_mapping_ids"] = []
            if letter == "F":
                if any(not x["necessary_conditions_consistent"] for x in joint["correspondences"]):
                    raise ValueError("Joint endpoint features violate a mathematical necessary condition.")
                result["reason"] = "E_PLUS_REDUNDANT_DERIVED_LENGTH_ANGLE_RELATIONS_NO_EXTRA_FILTER"
        result["effective_tolerance_native"] = tolerance
        result["approximation_sensitive"] = (maximum_residual > tolerance) if maximum_residual is not None else None
        results[key] = result
    joint["experiments"] = results
    joint["absolute_contact_distances_native"] = distances
    joint["relative_baseline_tolerance"] = absolute/radius if radius > 0 else None
    joint["arc_fitting_errors_native"] = errors
    joint["arc_parameters_native"] = arc["native"]["parameters"]
    joint["leaf_geometry_type"] = leaf["geometry_type"]
    joint["leaf_boundary_side_index"] = boundary_side
    joint["leaf_thickness_over_radius"] = feature["leaf_thickness_over_radius"]
    joint["leaf_fitting_errors_native"] = leaf["native"]["errors"]
    joint["arc_leaf_gap_native"] = feature["arc_leaf_gap_over_radius"]*radius
    joint["arc_leaf_gap_over_radius"] = feature["arc_leaf_gap_over_radius"]
    return joint
