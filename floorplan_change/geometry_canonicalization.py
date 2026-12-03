"""Additive mathematical geometry hypotheses; original vector topology stays authoritative."""

from collections import defaultdict
import hashlib
import json
import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from backend.geometry.space_grounding_geometry import fit_arc
from floorplan_change.symbol_guided_geometry import _bezier, _roots


RULE: dict[str, Any] = {
    "version": "geometry_canonicalization/1.1",
    "endpoint_tolerance_pdf_pt": .1,
    "line_max_error_pdf_pt": .1,
    "line_join_angle_degrees": 1.,
    "arc_max_radial_error_pdf_pt": .25,
    "arc_normalized_rms_max": .005,
    "arc_curvature_cv_max": .2,
    "arc_min_sweep_degrees": 30.,
    "arc_max_sweep_degrees": 360.001,
    "polyline_arc_min_segments": 4,
    "polyline_arc_max_turn_degrees": 45.,
    "circle_design_condition_max": 1e6,
    "rectangle_angle_error_degrees": 1.,
    "curve_fit_samples": 25,
    "curve_error_samples": 129,
    "polyline_objective_quadrature_order": 8,
    "circle_optimizer_tolerance": 1e-10,
    "circle_optimizer_max_evaluations": 100,
    "numerical_angle_epsilon_radians": 1e-7,
    "circle_objective": "ARC_LENGTH_WEIGHTED_RADIAL_MEAN_SQUARE",
    "intersection_grid_pdf_pt": 8.,
    "numerical_epsilon_pdf_pt": 1e-7,
    "hypotheses_are_objects": False,
    "topology": "SOURCE_EDGES_AND_CONTACTS_RETAINED_NOT_REPLACED_BY_MODELS",
}


def _points(value: Any) -> np.ndarray:
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Geometry requires a finite Nx2 point array.")
    return points


def _straight_vertices(points: np.ndarray, closed: bool = False) -> np.ndarray:
    """Remove only numerically redundant vertices, not geometric corners."""
    p = points[:-1] if closed else points
    before = p-np.roll(p, 1, axis=0)
    after = np.roll(p, -1, axis=0)-p
    cross = before[:, 0]*after[:, 1]-before[:, 1]*after[:, 0]
    dot = np.sum(before*after, axis=1)
    redundant = (dot > 0) & (np.abs(np.arctan2(cross, dot)) <= RULE["numerical_angle_epsilon_radians"])
    if not closed:
        redundant[[0, -1]] = False
    kept = p[~redundant]
    return np.vstack([kept, kept[0]]) if closed and len(kept) else kept


def _arc_quadrature(points: np.ndarray, control: Any) -> tuple[np.ndarray, np.ndarray]:
    order = RULE["curve_fit_samples"] if control is not None else RULE["polyline_objective_quadrature_order"]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = (nodes+1)/2
    if control is not None:
        x, y = _bezier(control)
        samples = np.c_[x(t), y(t)]
        weights = weights*np.hypot(x.deriv()(t), y.deriv()(t))/2
    else:
        delta = np.diff(points, axis=0)
        samples = (points[:-1, None]+t[None, :, None]*delta[:, None]).reshape(-1, 2)
        weights = (np.linalg.norm(delta, axis=1)[:, None]*weights[None]/2).ravel()
    return samples, weights/weights.sum()


def fit_line(points: Any, scale: float = 1.) -> dict[str, Any]:
    p = _points(points)
    if len(p) < 2:
        raise ValueError("A line requires at least two points.")
    delta = p[-1]-p[0]
    length = float(np.linalg.norm(delta))
    if length <= RULE["numerical_epsilon_pdf_pt"]*scale:
        return {"status": "UNRESOLVED", "reasons": ["DEGENERATE_ENDPOINTS"]}
    direction = delta/length
    projection = (p-p[0])@direction
    deviations = np.linalg.norm(p-(p[0]+projection[:, None]*direction), axis=1)
    pieces = np.diff(p, axis=0)
    lengths = np.linalg.norm(pieces, axis=1)
    if np.any(lengths <= RULE["numerical_epsilon_pdf_pt"]*scale):
        return {"status": "UNRESOLVED", "reasons": ["ZERO_LENGTH_SEGMENT"]}
    turns = np.degrees(np.arccos(np.clip(pieces@direction/lengths, -1, 1)))
    reasons = []
    if float(deviations.max()) > RULE["line_max_error_pdf_pt"]*scale:
        reasons.append("COLLINEARITY_ERROR")
    if float(turns.max()) > RULE["line_join_angle_degrees"]:
        reasons.append("DIRECTION_OR_BACKTRACK")
    start, end = p[0], p[-1]
    if tuple(start) > tuple(end):
        start, end = end, start
    direction = (end-start)/length
    return {
        "status": "ACCEPTED_HYPOTHESIS" if not reasons else "UNRESOLVED", "reasons": reasons,
        "parameters": {"start": start.tolist(), "end": end.tolist(),
                       "direction_vector": direction.tolist(), "length": length,
                       "orientation_degrees": float(math.degrees(math.atan2(*direction[::-1])) % 180)},
        "errors": {"max_deviation": float(deviations.max()),
                   "rms_deviation": float(np.sqrt(np.mean(deviations**2))),
                   "normalized_rms": float(np.sqrt(np.mean(deviations**2))/length),
                   "max_direction_error_degrees": float(turns.max())},
    }


def fit_circular_arc(points: Any, scale: float = 1., control: Any = None) -> dict[str, Any]:
    original = _points(points)
    p = _straight_vertices(original) if control is None and len(original) >= 3 else original
    if len(p) < 3:
        return {"status": "UNRESOLVED", "reasons": ["INSUFFICIENT_POINTS"]}
    origin = p.mean(axis=0)
    size = float(np.linalg.norm(p-origin, axis=1).max())
    if size <= RULE["numerical_epsilon_pdf_pt"]*scale:
        return {"status": "UNRESOLVED", "reasons": ["DEGENERATE_POINTS"]}
    q = (p-origin)/size
    design = np.c_[2*q, np.ones(len(q))]
    condition = float(np.linalg.cond(design))
    if not math.isfinite(condition) or condition > RULE["circle_design_condition_max"]:
        return {"status": "UNRESOLVED", "reasons": ["ILL_CONDITIONED_CIRCLE"],
                "errors": {"design_condition": condition if math.isfinite(condition) else None}}
    if control is not None:
        legacy = fit_arc((_points(control)-origin)/size)
        center = np.asarray(legacy["center"])*size+origin
        radius = float(legacy["radius"]*size)
    else:
        x, y, k = np.linalg.lstsq(design, np.sum(q*q, axis=1), rcond=None)[0]
        center = np.array([x, y])*size+origin
        radius = float(math.sqrt(max(0., k+x*x+y*y))*size)
    if radius <= RULE["numerical_epsilon_pdf_pt"]*scale:
        return {"status": "UNRESOLVED", "reasons": ["DEGENERATE_RADIUS"]}
    objective_points, weights = _arc_quadrature(original, control)
    objective_points = (objective_points-origin)/size
    root_weights = np.sqrt(weights)

    def residual(parameters: np.ndarray) -> np.ndarray:
        return root_weights*(np.linalg.norm(objective_points-parameters[:2], axis=1)-parameters[2])

    def jacobian(parameters: np.ndarray) -> np.ndarray:
        delta = parameters[:2]-objective_points
        distances = np.linalg.norm(delta, axis=1)
        directions = np.divide(delta, distances[:, None], out=np.zeros_like(delta),
                               where=distances[:, None] > 0)
        return root_weights[:, None]*np.c_[directions, -np.ones(len(delta))]

    initial = np.r_[(center-origin)/size, radius/size]
    initial_rms = float(np.linalg.norm(residual(initial))*size)
    tolerance = RULE["circle_optimizer_tolerance"]
    optimized = least_squares(
        residual, initial, jac=jacobian, bounds=([-np.inf, -np.inf, 0.], [np.inf]*3),
        ftol=tolerance, xtol=tolerance, gtol=tolerance,
        max_nfev=RULE["circle_optimizer_max_evaluations"])
    center = optimized.x[:2]*size+origin
    radius = float(optimized.x[2]*size)
    rms = float(np.linalg.norm(optimized.fun)*size)
    if radius <= RULE["numerical_epsilon_pdf_pt"]*scale:
        return {"status": "UNRESOLVED", "reasons": ["DEGENERATE_RADIUS"]}
    angles = np.unwrap(np.arctan2(p[:, 1]-center[1], p[:, 0]-center[0]))
    changes = np.diff(angles)
    sweep = float(np.degrees(angles[-1]-angles[0]))
    edges = np.diff(p, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    valid = lengths > RULE["numerical_epsilon_pdf_pt"]*scale
    turns = np.arctan2(edges[:-1, 0]*edges[1:, 1]-edges[:-1, 1]*edges[1:, 0],
                      np.sum(edges[:-1]*edges[1:], axis=1))
    meaningful = turns[np.abs(turns) > RULE["numerical_angle_epsilon_radians"]]
    consistent = bool(np.all(meaningful >= 0) or np.all(meaningful <= 0))
    angular_consistent = bool(np.all(changes >= -1e-7) or np.all(changes <= 1e-7))
    if control is None:
        samples = np.vstack([original, (original[:-1]+original[1:])/2])
        radial_extrema = list(np.linalg.norm(original-center, axis=1))
        for a, b in zip(original[:-1], original[1:]):
            d = b-a
            t = float(np.clip(np.dot(center-a, d)/np.dot(d, d), 0, 1)) if np.dot(d, d) else 0.
            radial_extrema.append(float(np.linalg.norm(a+t*d-center)))
    else:
        xpoly, ypoly = _bezier(control)
        stationary = (xpoly-center[0])*xpoly.deriv()+(ypoly-center[1])*ypoly.deriv()
        times = [0., 1., *_roots(stationary)]
        radial_extrema = [math.hypot(xpoly(t)-center[0], ypoly(t)-center[1]) for t in times]
        times = np.linspace(0, 1, RULE["curve_error_samples"])
        samples = np.c_[xpoly(times), ypoly(times)]
    residuals = np.linalg.norm(samples-center, axis=1)-radius
    sampled_rms = float(np.sqrt(np.mean(residuals**2)))
    maximum = max(abs(value-radius) for value in radial_extrema)
    max_turn = float(np.degrees(np.abs(turns).max())) if len(turns) else 0.
    chords = np.linalg.norm(p[2:]-p[:-2], axis=1)
    curvatures = 2*np.abs(np.sin(turns))/np.maximum(chords, RULE["numerical_epsilon_pdf_pt"]*scale)
    mean_curvature = float(curvatures.mean()) if len(curvatures) else 0.
    curvature_cv = float(curvatures.std()/mean_curvature) if mean_curvature else 0.
    reasons = []
    if not optimized.success:
        reasons.append("RADIAL_OPTIMIZATION_FAILED")
    if not RULE["arc_min_sweep_degrees"] <= abs(sweep) <= RULE["arc_max_sweep_degrees"]:
        reasons.append("SWEEP_OUT_OF_RANGE")
    if not consistent or not angular_consistent or not valid.all():
        reasons.append("DIRECTION_OR_CURVATURE_REVERSAL")
    if curvature_cv > RULE["arc_curvature_cv_max"]:
        reasons.append("NONUNIFORM_CURVATURE")
    if control is None and (len(p)-1 < RULE["polyline_arc_min_segments"] or
                            max_turn > RULE["polyline_arc_max_turn_degrees"]):
        reasons.append("INSUFFICIENT_SEGMENTS_OR_CORNER")
    if maximum > RULE["arc_max_radial_error_pdf_pt"]*scale or rms/radius > RULE["arc_normalized_rms_max"]:
        reasons.append("RADIAL_ERROR")
    return {
        "status": "ACCEPTED_HYPOTHESIS" if not reasons else "UNRESOLVED", "reasons": reasons,
        "parameters": {"center": center.tolist(), "radius": radius,
                       "start_angle_degrees": float(np.degrees(angles[0]) % 360),
                       "end_angle_degrees": float(np.degrees(angles[-1]) % 360),
                       "signed_sweep_degrees": sweep, "sweep_degrees": abs(sweep),
                       "rotation_direction": "CLOCKWISE_Y_DOWN" if sweep >= 0 else "COUNTERCLOCKWISE_Y_DOWN",
                       "curvature": 1/radius,
                       "direction_consistent": angular_consistent, "curvature_sign_consistent": consistent},
        "errors": {"radial_rms": rms, "normalized_rms": rms/radius,
                   "initial_radial_rms": initial_rms, "sampled_radial_rms": sampled_rms,
                   "max_radial_deviation": maximum, "design_condition": condition,
                   "max_vertex_turn_degrees": max_turn, "curvature_cv": curvature_cv,
                   "max_angular_gap_degrees": float(np.degrees(np.abs(changes).max()))},
        "optimization": {"objective": RULE["circle_objective"], "variables": ["center_x", "center_y", "radius"],
                         "coordinates": "CENTERED_AND_SIZE_NORMALIZED",
                         "success": bool(optimized.success), "status": int(optimized.status),
                         "evaluations": int(optimized.nfev), "message": str(optimized.message),
                         "source_vertices": len(original), "nonredundant_vertices": len(p),
                         "quadrature_points": len(objective_points)},
    }


def fit_rectangle(points: Any, scale: float = 1.) -> dict[str, Any]:
    original = _points(points)
    if len(original) < 5:
        return {"status": "UNRESOLVED", "reasons": ["NOT_FOUR_SIDES"]}
    closure = float(np.linalg.norm(original[-1]-original[0]))
    p = _straight_vertices(original, closed=True)
    if len(p) != 5:
        return {"status": "UNRESOLVED", "reasons": ["NOT_FOUR_SIDES"]}
    corners = p[:4]
    sides = np.roll(corners, -1, axis=0)-corners
    lengths = np.linalg.norm(sides, axis=1)
    if np.any(lengths <= RULE["numerical_epsilon_pdf_pt"]*scale):
        return {"status": "UNRESOLVED", "reasons": ["DEGENERATE_SIDE"]}
    unit = sides/lengths[:, None]
    adjacent = np.degrees(np.arccos(np.clip(np.sum(unit*np.roll(unit, -1, axis=0), axis=1), -1, 1)))
    ortho = float(np.max(np.abs(adjacent-90)))
    parallel = np.degrees(np.arccos(np.clip(-np.sum(unit[:2]*unit[2:], axis=1), -1, 1)))
    turn_cross = sides[:, 0]*np.roll(sides, -1, axis=0)[:, 1]-sides[:, 1]*np.roll(sides, -1, axis=0)[:, 0]
    center = corners.mean(axis=0)
    width = float(np.mean(lengths[[0, 2]]))
    height = float(np.mean(lengths[[1, 3]]))
    direction = unit[0]-unit[2] if width >= height else unit[1]-unit[3]
    if np.linalg.norm(direction) <= 1e-12:
        return {"status": "UNRESOLVED", "reasons": ["OPPOSITE_SIDES_SAME_DIRECTION"]}
    direction /= np.linalg.norm(direction)
    width, height = max(width, height), min(width, height)
    angle = float(math.degrees(math.atan2(*direction[::-1])) % 180)
    if abs(width-height) <= RULE["numerical_epsilon_pdf_pt"]*scale:
        angle %= 90
    direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    normal = np.array([-direction[1], direction[0]])
    model = np.array([center-direction*width/2-normal*height/2,
                      center+direction*width/2-normal*height/2,
                      center+direction*width/2+normal*height/2,
                      center-direction*width/2+normal*height/2])
    errors = np.linalg.norm(corners[:, None]-model[None, :], axis=2).min(axis=1)
    starts, delta = model, np.roll(model, -1, axis=0)-model
    projections = np.clip(np.sum((original[:, None]-starts)*delta, axis=2)/np.sum(delta*delta, axis=1), 0, 1)
    boundary_errors = np.linalg.norm(original[:, None]-starts-projections[:, :, None]*delta, axis=2).min(axis=1)
    reasons = []
    if closure > RULE["endpoint_tolerance_pdf_pt"]*scale:
        reasons.append("NOT_CLOSED")
    if ortho > RULE["rectangle_angle_error_degrees"] or float(parallel.max()) > RULE["rectangle_angle_error_degrees"]:
        reasons.append("NONORTHOGONAL_OR_NONPARALLEL")
    if not (np.all(turn_cross > 0) or np.all(turn_cross < 0)):
        reasons.append("NONCONVEX_OR_SELF_CROSSING")
    if max(errors.max(), boundary_errors.max()) > RULE["line_max_error_pdf_pt"]*scale:
        reasons.append("RECTANGLE_MODEL_ERROR")
    return {
        "status": "ACCEPTED_HYPOTHESIS" if not reasons else "UNRESOLVED", "reasons": reasons,
        "parameters": {"corners": model.tolist(), "source_corners": corners.tolist(),
                       "center": center.tolist(), "width": width, "height": height,
                       "orientation_degrees": angle},
        "errors": {"closure": closure, "orthogonality_degrees": ortho,
                   "opposite_parallelism_degrees": parallel.tolist(),
                   "max_corner_deviation": float(errors.max()),
                   "max_boundary_deviation": float(boundary_errors.max()),
                   "rms_corner_deviation": float(np.sqrt(np.mean(errors**2))),
                   "normalized_rms": float(np.sqrt(np.mean(errors**2))/max(width, height))},
    }


def edge_topology(primitives: dict[str, Any], scale: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    edges, curve_ends, curve_end_sources = [], [], []
    for pid, primitive in primitives.items():
        for i, points in enumerate(primitive["segments_native"]):
            delta = np.asarray(points[1])-points[0]
            length = float(np.linalg.norm(delta))
            edges.append({"id": pid+f":edge:{i}", "primitive_id": pid, "points": points,
                          "original_segment_id": primitive["existing_segment_ids"][i],
                          "length_native": length,
                          "direction_vector": (delta/length).tolist() if length else None,
                          "chain_eligible": primitive["kind"] == "l"})
        if primitive["kind"] == "c":
            curve_ends.extend([primitive["control_native"][0], primitive["control_native"][-1]])
            curve_end_sources.extend([{"primitive_id": pid, "control_index": i} for i in (0, 3)])
    endpoints = [p for e in edges for p in e["points"]]+curve_ends
    if not endpoints:
        return edges, {"endpoint_nodes": [], "straight_edge_contacts": [], "chains": []}
    array = np.asarray(endpoints)
    parent = list(range(len(array)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in cKDTree(array).query_pairs(RULE["endpoint_tolerance_pdf_pt"]*scale, output_type="ndarray"):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(len(array)):
        members[find(i)].append(i)
    nodes, endpoint_node = [], {}
    adjacency: dict[int, list[int]] = defaultdict(list)
    for indices in members.values():
        nid = len(nodes)
        for i in indices:
            endpoint_node[i] = nid
            if i < 2*len(edges):
                adjacency[nid].append(i//2)
        nodes.append({"id": nid, "source_endpoint_indices": indices,
                      "source_positions": array[indices].tolist(),
                      "coordinate_spread": float(np.linalg.norm(array[indices]-array[indices[0]], axis=1).max()),
                      "incidence_count": len(indices)})
    for i, edge in enumerate(edges):
        edge["endpoint_node_ids"] = [endpoint_node[2*i], endpoint_node[2*i+1]]
    visited, chains = set(), []
    for seed, edge in enumerate(edges):
        if seed in visited or not edge["chain_eligible"]:
            continue
        component = [seed]
        visited.add(seed)
        points = list(edge["points"])
        for reverse in (False, True):
            if reverse:
                component.reverse()
                points.reverse()
            node = endpoint_node[2*component[-1]+(0 if reverse else 1)]
            while nodes[node]["incidence_count"] == 2:
                choices = [j for j in adjacency[node] if j not in visited and edges[j]["chain_eligible"]]
                if len(choices) != 1:
                    break
                j = choices[0]
                next_edge = edges[j]
                start = 0 if next_edge["endpoint_node_ids"][0] == node else 1
                if math.dist(points[-1], next_edge["points"][start]) > RULE["endpoint_tolerance_pdf_pt"]*scale:
                    break
                # The full edge graph retains both endpoints of any nonzero joint gap.
                points.append(next_edge["points"][1-start])
                component.append(j)
                visited.add(j)
                node = next_edge["endpoint_node_ids"][1-start]
        vectors = np.diff(np.asarray(points), axis=0)
        turns = np.degrees(np.arctan2(
            vectors[:-1, 0]*vectors[1:, 1]-vectors[:-1, 1]*vectors[1:, 0],
            np.sum(vectors[:-1]*vectors[1:], axis=1))).tolist()
        gaps = [min(math.dist(a, b) for a in edges[i]["points"] for b in edges[j]["points"])
                for i, j in zip(component[:-1], component[1:])]
        joins = []
        for i, j, gap in zip(component[:-1], component[1:], gaps):
            a, b = np.asarray(edges[i]["points"])
            c, d = np.asarray(edges[j]["points"])
            length_a, length_b = np.linalg.norm(b-a), np.linalg.norm(d-c)
            if not length_a or not length_b:
                continue
            direction = (b-a)/length_a
            projected = (np.array([c, d])-a)@direction
            orthogonal = np.linalg.norm(np.array([c, d])-a-projected[:, None]*direction, axis=1)
            joins.append({
                "edge_ids": [edges[i]["id"], edges[j]["id"]],
                "endpoint_distance_native": gap,
                "relative_angle_degrees": float(np.degrees(np.arccos(
                    np.clip(abs(np.dot(b-a, d-c))/(length_a*length_b), 0, 1)))),
                "orthogonal_distance_native": float(orthogonal.max()),
                "projection_overlap_native": float(max(0., min(length_a, projected.max())-max(0., projected.min()))),
                "projection_gap_native": float(max(0., max(0., projected.min())-min(length_a, projected.max()))),
            })
        chains.append({"edge_indices": component, "points": points,
                       "joint_angles_degrees": turns, "original_endpoint_join_gaps_native": gaps,
                       "join_observations": joins})
    # Exact straight-edge contacts supplement the retained original edge graph.
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    contacts = []
    if edges:
        lines = np.asarray([e["points"] for e in edges])
        boxes = np.c_[lines.min(axis=1), lines.max(axis=1)]
        cell = RULE["intersection_grid_pdf_pt"]*scale
        for i, (a, b) in enumerate(lines):
            x1, y1, x2, y2 = np.floor(boxes[i]/cell).astype(int)
            cells = [(x, y) for x in range(x1, x2+1) for y in range(y1, y2+1)]
            neighbors = sorted({j for c in cells for j in grid[c]})
            if neighbors:
                js = np.asarray(neighbors)
                keep = np.all(boxes[js, :2] <= boxes[i, 2:]+1e-9, axis=1) & np.all(
                    boxes[js, 2:] >= boxes[i, :2]-1e-9, axis=1)
                js = js[keep]
                if len(js):
                    c, d = lines[js, 0], lines[js, 1]
                    u, v = b-a, d-c
                    determinant = u[0]*v[:, 1]-u[1]*v[:, 0]
                    valid = np.abs(determinant) > 1e-12
                    safe = np.where(valid, determinant, 1.)
                    delta = c-a
                    t = (delta[:, 0]*v[:, 1]-delta[:, 1]*v[:, 0])/safe
                    s = (delta[:, 0]*u[1]-delta[:, 1]*u[0])/safe
                    hits = np.flatnonzero(valid & (t >= -1e-9) & (t <= 1+1e-9) & (s >= -1e-9) & (s <= 1+1e-9))
                    for k in hits:
                        contacts.append({"edge_ids": [edges[i]["id"], edges[int(js[k])]["id"]],
                                         "parameters": [float(t[k]), float(s[k])],
                                         "point_native": (a+t[k]*u).tolist()})
            for c in cells:
                grid[c].append(i)
    return edges, {"endpoint_nodes": nodes, "straight_edge_contacts": contacts, "chains": chains,
                   "curve_endpoint_sources_after_edge_endpoints": curve_end_sources,
                   "collinear_overlaps": "ORIGINAL_EDGES_RETAINED_NOT_DEDUPLICATED",
                   "curve_intersections": "ORIGINAL_CURVE_SUPPORT_RETAINED_NOT_PLANARIZED"}


def canonicalize(vectors: dict[str, Any]) -> dict[str, Any]:
    frame = vectors["frame"]
    scale = float(frame["render_scale"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("A finite positive native/PDF scale is required.")
    matrix = np.asarray(frame["pdf_metadata"]["native_to_page"]["matrix"], dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[2], [0, 0, 1], atol=1e-12, rtol=0) or
            not np.allclose(matrix[:2, :2].T@matrix[:2, :2], np.eye(2)/scale**2, atol=1e-10)):
        raise ValueError("Canonical circles require a similarity native-to-page transform.")
    primitives = vectors["primitives"]
    edges, topology = edge_topology(primitives, scale)
    edges_by_id = {e["id"]: e for e in edges}
    geometries, attempts = [], []

    def transform(points: Any) -> list:
        p = _points(points)
        homogeneous = np.c_[p, np.ones(len(p))]@matrix.T
        return (homogeneous[:, :2]/homogeneous[:, 2:]).tolist()

    def emit(kind: str, fit: dict[str, Any], ids: list[str], method: str,
             edge_ids: list[str], source_points: Any) -> None:
        ids = sorted(set(ids))
        gid = frame["frame_id"]+":canonical:"+hashlib.sha256(
            json.dumps([RULE["version"], kind, ids, edge_ids, method]).encode()).hexdigest()[:20]
        record = {"canonical_geometry_id": gid, "frame_id": frame["frame_id"],
                  "geometry_type": kind, "status": fit["status"],
                  "source_primitive_ids": ids, "source_edge_ids": edge_ids,
                  "original_segment_ids": sorted({s for i in ids for s in primitives[i]["existing_segment_ids"]}),
                  "source_path_ids": sorted({primitives[i]["path_id"] for i in ids}),
                  "native": {"unit": "PIXEL", "original_points": _points(source_points).tolist()},
                  "pdf_page": {"unit": "POINT", "original_points": transform(source_points)},
                  "method": method, "fit": fit}
        if fit["status"] != "ACCEPTED_HYPOTHESIS":
            attempts.append(record)
            return
        params = fit["parameters"]
        if kind in ("LINE", "CIRCULAR_ARC") and edge_ids:
            support = np.asarray([edges_by_id[e]["points"] for e in edge_ids])
            if kind == "LINE":
                a, b = np.asarray(params["start"]), np.asarray(params["end"])
                d = b-a
                points = support.reshape(-1, 2)
                t = np.clip((points-a)@d/np.dot(d, d), 0, 1)
                deviations = np.linalg.norm(points-a-t[:, None]*d, axis=1)
                maximum = float(deviations.max())
                limit = RULE["line_max_error_pdf_pt"]*scale
                original_vectors = support[:, 1]-support[:, 0]
                lengths = np.linalg.norm(original_vectors, axis=1)
                direction = d/np.linalg.norm(d)
                cosines = np.divide(np.abs(original_vectors@direction), lengths,
                                    out=np.zeros(len(lengths)), where=lengths > 0)
                angular_error = float(np.degrees(np.arccos(np.clip(cosines, 0, 1))).max())
                fit["errors"]["max_original_direction_error_degrees"] = angular_error
                if angular_error > RULE["line_join_angle_degrees"]:
                    fit["reasons"].append("ORIGINAL_SEGMENT_DIRECTION")
            else:
                center = np.asarray(params["center"])
                a, b = support[:, 0], support[:, 1]
                d = b-a
                denominator = np.sum(d*d, axis=1)
                t = np.clip(np.divide(np.sum((center-a)*d, axis=1), denominator,
                                      out=np.zeros(len(d)), where=denominator > 0), 0, 1)
                extremes = np.vstack([a, b, a+t[:, None]*d])
                maximum = float(np.abs(np.linalg.norm(extremes-center, axis=1)-params["radius"]).max())
                limit = RULE["arc_max_radial_error_pdf_pt"]*scale
            fit["errors"]["max_original_support_deviation"] = maximum
            if maximum > limit or fit["reasons"]:
                fit["status"] = "UNRESOLVED"
                record["status"] = "UNRESOLVED"
                if maximum > limit:
                    fit["reasons"].append("ORIGINAL_SUPPORT_ERROR")
                attempts.append(record)
                return
        pdf = dict(params)
        for key in ("start", "end", "center"):
            if key in params:
                pdf[key] = transform([params[key]])[0]
        for key in ("corners", "source_corners"):
            if key in params:
                pdf[key] = transform(params[key])
        for key in ("length", "radius", "width", "height"):
            if key in pdf:
                pdf[key] /= scale
        if kind == "CIRCULAR_ARC":
            start = math.radians(params["start_angle_degrees"])
            end = start+math.radians(params["signed_sweep_degrees"])
            center = np.asarray(params["center"])
            ends = center+params["radius"]*np.array([[math.cos(start), math.sin(start)],
                                                     [math.cos(end), math.sin(end)]])
            transformed = np.asarray(transform(ends))-pdf["center"]
            pdf["start_angle_degrees"] = float(np.degrees(np.arctan2(*transformed[0, ::-1])) % 360)
            sign = float(np.linalg.det(matrix[:2, :2]))
            pdf["signed_sweep_degrees"] = params["signed_sweep_degrees"]*math.copysign(1, sign)
            pdf["end_angle_degrees"] = (pdf["start_angle_degrees"]+pdf["signed_sweep_degrees"]) % 360
            pdf["curvature"] = params["curvature"]*scale
            pdf["rotation_direction"] = ("CLOCKWISE_Y_DOWN" if pdf["signed_sweep_degrees"] >= 0
                                          else "COUNTERCLOCKWISE_Y_DOWN")
        elif kind == "LINE":
            direction = np.asarray(pdf["end"])-pdf["start"]
            direction /= np.linalg.norm(direction)
            pdf["direction_vector"] = direction.tolist()
            pdf["orientation_degrees"] = float(np.degrees(np.arctan2(*direction[::-1])) % 180)
        elif kind == "RECTANGLE":
            direction = np.asarray(pdf["corners"][1])-pdf["corners"][0]
            pdf["orientation_degrees"] = float(np.degrees(np.arctan2(*direction[::-1])) % 180)
        geometries.append({
            "canonical_geometry_id": gid, "frame_id": frame["frame_id"], "geometry_type": kind,
            "status": "ACCEPTED_MATHEMATICAL_HYPOTHESIS_NOT_OBJECT",
            "method": method, "source_primitive_ids": ids, "source_edge_ids": edge_ids,
            "original_segment_ids": record["original_segment_ids"],
            "source_path_ids": record["source_path_ids"],
            "native": {"unit": "PIXEL", "parameters": params, "errors": fit["errors"]},
            "fitting": fit.get("optimization"),
            "pdf_page": {"unit": "POINT", "parameters": pdf, "errors": {
                key: value/scale if key in {
                    "max_deviation", "rms_deviation", "radial_rms", "max_radial_deviation",
                    "closure", "max_corner_deviation", "rms_corner_deviation",
                    "max_original_support_deviation",
                    "initial_radial_rms", "sampled_radial_rms", "max_boundary_deviation",
                } else value for key, value in fit["errors"].items()}},
            "source_points_native": _points(source_points).tolist(),
            "traversal_basis": "SOURCE_POINTS_ORDER_ORIGINAL_EDGE_DIRECTIONS_RETAINED_IN_TOPOLOGY",
            "topology_basis": "RETAINED_SOURCE_EDGE_IDS_ENDPOINT_NODES_AND_CONTACTS",
            "source_context_flags": sorted({f for i in ids for f in primitives[i]["context_flags"]}),
            "grounded_object_id": None,
        })

    for chain in topology["chains"]:
        members = [edges[i] for i in chain["edge_indices"]]
        points = np.asarray(chain["points"])
        ids = [e["primitive_id"] for e in members]
        edge_ids = [e["id"] for e in members]
        if len(members) >= 2:
            emit("CIRCULAR_ARC", fit_circular_arc(points, scale), ids,
                 "CONNECTED_POLYLINE_CIRCLE_FIT", edge_ids, points)
        # Partition at direction changes, retaining original joints and all interior contacts.
        first = 0
        for last in range(2, len(points)+1):
            trial = fit_line(points[first:last], scale)
            if trial["status"] != "ACCEPTED_HYPOTHESIS":
                stop = last-1
                if stop-first >= 2:
                    emit("LINE", fit_line(points[first:stop], scale), ids[first:stop-1],
                         "CONTINUOUS_COLLINEAR_SEGMENTS", edge_ids[first:stop-1], points[first:stop])
                first = stop-1
        if len(points)-first >= 2:
            emit("LINE", fit_line(points[first:], scale), ids[first:],
                 "CONTINUOUS_COLLINEAR_SEGMENTS", edge_ids[first:], points[first:])
        if np.linalg.norm(points[-1]-points[0]) <= RULE["endpoint_tolerance_pdf_pt"]*scale:
            emit("RECTANGLE", fit_rectangle(points, scale), ids, "CLOSED_LINE_CHAIN", edge_ids, points)
    for pid, primitive in primitives.items():
        if primitive["kind"] == "c":
            control = np.asarray(primitive["control_native"])
            t = np.linspace(0, 1, RULE["curve_fit_samples"])[:, None]
            samples = (1-t)**3*control[0]+3*(1-t)**2*t*control[1]+3*(1-t)*t*t*control[2]+t**3*control[3]
            emit("CIRCULAR_ARC", fit_circular_arc(samples, scale, control), [pid],
                 "CUBIC_RADIAL_CIRCLE_FIT_INITIALIZED_BY_EXISTING_FIT_ARC", [], samples)
        elif primitive["kind"] in ("qu", "re"):
            points = [segment[0] for segment in primitive["segments_native"]]
            points.append(points[0])
            emit("RECTANGLE", fit_rectangle(points, scale), [pid], "EXPLICIT_QUADRILATERAL",
                 [pid+f":edge:{i}" for i in range(4)], points)
    index: dict[str, list[str]] = {pid: [] for pid in primitives}
    for geometry in geometries:
        for pid in geometry["source_primitive_ids"]:
            index[pid].append(geometry["canonical_geometry_id"])
    return {"version": RULE["version"], "frame": frame, "rule": RULE,
            "geometries": geometries, "unresolved_hypothesis_attempts": attempts,
            "source_primitive_to_canonical_ids": index, "topology": {"source_edges": edges, **topology},
            "unresolved_primitive_ids": [pid for pid, models in index.items() if not models],
            "multiple_hypothesis_primitive_ids": [pid for pid, models in index.items() if len(models) > 1],
            "source_geometry_authoritative": True}
