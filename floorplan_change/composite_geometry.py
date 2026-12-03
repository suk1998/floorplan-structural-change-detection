"""Local relationships between unchanged canonical models, not building objects."""

from collections import Counter, defaultdict
from itertools import combinations
import math
from typing import Any

import numpy as np

from floorplan_change.geometry_canonicalization import RULE as CANONICAL_RULE
from floorplan_change.symbol_guided_geometry import (
    RULE as MOTIF_RULE, _components, _id, bounds, line_relations, segment_nearest,
)


RULE = {
    "version": "composite_geometric_pattern_analysis/1",
    "canonical_version": "geometry_canonicalization/1.1",
    "radius_multipliers": [2, 4, 8],
    "contact_tolerance_native_px": MOTIF_RULE["contact_tolerance_native_px"],
    "parallel_angle_degrees": MOTIF_RULE["parallel_angle_degrees"],
    "parallel_overlap_min": MOTIF_RULE["parallel_overlap_min_fraction_of_longer_segment"],
    "parallel_gap_min_native_px": MOTIF_RULE["parallel_gap_min_native_px"],
    "parallel_gap_max_anchor_radii": 1,
    "parallel_line_min_anchor_radii": 1,
    "index_cell_pdf_pt": CANONICAL_RULE["intersection_grid_pdf_pt"],
    "numerical_epsilon_pdf_pt": CANONICAL_RULE["numerical_epsilon_pdf_pt"],
    "angular_epsilon_radians": CANONICAL_RULE["numerical_angle_epsilon_radians"],
    "scope": "COMPLETE_SOURCE_SUPPORT_IN_EXISTING_DISKS_PARTIAL_REFERENCES_RETAINED",
    "context_policy": "RETAIN_ALL_NODES_COMBINE_EXISTING_NONANNOTATION_STROKED_SUPPORT_ONLY",
    "arc_leaf_gate": "EXISTING_CENTER_AND_AT_LEAST_ONE_ARC_ENDPOINT_TO_LINE_CONTACT",
    "leaf_representations": "CANONICAL_LINE_OR_ANY_OBSERVED_RECTANGLE_BOUNDARY_SIDE_NO_NEW_MODEL_OR_ASPECT_GATE",
    "frame_evidence": "PIVOT_CONTACT_OR_OBSERVED_RECTANGLE_NOT_ARCHITECTURAL_FRAME_CONFIRMATION",
    "semantic_filtering": False, "combined_score": None, "grounding": False,
}


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0]*b[1]-a[1]*b[0])


def relative_angle(a: Any, b: Any) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if not np.linalg.norm(a) or not np.linalg.norm(b):
        raise ValueError("An angle requires two nonzero directions.")
    return float(np.degrees(np.arctan2(abs(_cross(a, b)), abs(float(a@b)))))


def _on_arc(point: Any, p: dict[str, Any]) -> bool:
    angle = math.atan2(point[1]-p["center"][1], point[0]-p["center"][0])
    start, sweep = map(math.radians, (p["start_angle_degrees"], p["signed_sweep_degrees"]))
    delta = ((angle-start)*math.copysign(1, sweep)) % (2*math.pi)
    return delta <= abs(sweep)+RULE["angular_epsilon_radians"] or 2*math.pi-delta <= RULE["angular_epsilon_radians"]


def geometry_points(model: dict[str, Any]) -> np.ndarray:
    p = model["native"]["parameters"]
    kind = model["geometry_type"]
    if kind == "LINE":
        return np.array([p["start"], p["end"]], dtype=float)
    if kind == "RECTANGLE":
        return np.asarray(p["corners"], dtype=float)
    angles = np.radians([p["start_angle_degrees"],
                         p["start_angle_degrees"]+p["signed_sweep_degrees"]])
    return np.asarray(p["center"])+p["radius"]*np.c_[np.cos(angles), np.sin(angles)]


def projection(model: dict[str, Any], direction: Any, origin: Any) -> tuple[float, float]:
    direction = np.asarray(direction, dtype=float)
    points = geometry_points(model)
    if model["geometry_type"] == "CIRCULAR_ARC":
        p = model["native"]["parameters"]
        extreme = [np.asarray(p["center"])+sign*p["radius"]*direction for sign in (-1, 1)]
        points = np.vstack([points, *[q[None] for q in extreme if _on_arc(q, p)]])
    values = (points-origin)@direction
    return float(values.min()), float(values.max())


def geometry_bbox(model: dict[str, Any]) -> list[float]:
    x, y = projection(model, [1, 0], [0, 0]), projection(model, [0, 1], [0, 0])
    return [x[0], y[0], x[1], y[1]]


def nearest(point: Any, model: dict[str, Any]) -> tuple[float, list[float]]:
    p = model["native"]["parameters"]
    kind = model["geometry_type"]
    if kind == "LINE":
        return segment_nearest(point, p["start"], p["end"])
    if kind == "RECTANGLE":
        q = geometry_points(model)
        return min((segment_nearest(point, a, b) for a, b in zip(q, np.roll(q, -1, axis=0))),
                   key=lambda item: item[0])
    delta = np.asarray(point)-p["center"]
    length = float(np.linalg.norm(delta))
    if length:
        q = np.asarray(p["center"])+p["radius"]*delta/length
        if _on_arc(q, p):
            return abs(length-p["radius"]), q.tolist()
    return min((float(np.linalg.norm(q-point)), q.tolist()) for q in geometry_points(model))


def _parts(model: dict[str, Any]) -> list[dict[str, Any]]:
    if model["geometry_type"] != "RECTANGLE":
        return [model]
    points = geometry_points(model)
    return [{"geometry_type": "LINE", "native": {"parameters": {"start": a, "end": b}}}
            for a, b in zip(points, np.roll(points, -1, axis=0))]


def intersections(a: dict[str, Any], b: dict[str, Any], epsilon: float) -> tuple[list, str]:
    """Analytic model intersections; coincident supports are explicitly non-point relations."""
    if a["geometry_type"] == "RECTANGLE" or b["geometry_type"] == "RECTANGLE":
        results, states = [], []
        for x in _parts(a):
            for y in _parts(b):
                points, state = intersections(x, y, epsilon)
                results.extend(points)
                states.append(state)
        return results, "COINCIDENT_SUPPORT_PRESENT" if any("COINCIDENT" in s for s in states) else "FINITE"
    pa, pb = a["native"]["parameters"], b["native"]["parameters"]
    if a["geometry_type"] == b["geometry_type"] == "LINE":
        x, y = geometry_points(a)
        u, v = geometry_points(b)
        d, e = y-x, v-u
        determinant = _cross(d, e)
        if abs(determinant) <= RULE["angular_epsilon_radians"]*np.linalg.norm(d)*np.linalg.norm(e):
            gap = min(segment_nearest(q, u, v)[0] for q in (x, y))
            gap = min(gap, *(segment_nearest(q, x, y)[0] for q in (u, v)))
            return [], "COINCIDENT_OR_COLLINEAR_OVERLAP" if gap <= epsilon else "FINITE"
        t, s = _cross(u-x, e)/determinant, _cross(u-x, d)/determinant
        return ([(x+t*d).tolist()] if 0 <= t <= 1 and 0 <= s <= 1 else []), "FINITE"
    if a["geometry_type"] == "CIRCULAR_ARC" and b["geometry_type"] == "LINE":
        return intersections(b, a, epsilon)
    if a["geometry_type"] == "LINE":
        x, y = geometry_points(a)
        d = y-x
        length = float(np.linalg.norm(d))
        direction = d/length
        center = np.asarray(pb["center"])
        along = float((center-x)@direction)
        foot = x+along*direction
        height2 = pb["radius"]**2-float(np.sum((center-foot)**2))
        if height2 < -epsilon*max(pb["radius"], epsilon):
            return [], "FINITE"
        offset = math.sqrt(max(0., height2))
        points = [x+t*direction for t in (along-offset, along+offset) if 0 <= t <= length]
        return [q.tolist() for q in points if _on_arc(q, pb)], "FINITE"
    ca, cb = np.asarray(pa["center"]), np.asarray(pb["center"])
    delta = cb-ca
    distance = float(np.linalg.norm(delta))
    ra, rb = pa["radius"], pb["radius"]
    if distance <= epsilon:
        return [], "COINCIDENT_CIRCLES_ARC_INTERVALS_UNRESOLVED" if abs(ra-rb) <= epsilon else "FINITE"
    if distance > ra+rb or distance < abs(ra-rb):
        return [], "FINITE"
    along = (ra*ra-rb*rb+distance*distance)/(2*distance)
    height = math.sqrt(max(0., ra*ra-along*along))
    d = delta/distance
    base = ca+along*d
    normal = np.array([-d[1], d[0]])
    return [q.tolist() for q in (base+height*normal, base-height*normal)
            if _on_arc(q, pa) and _on_arc(q, pb)], "FINITE"


def geometry_distance(a: dict[str, Any], b: dict[str, Any], epsilon: float) -> tuple[float, list, str]:
    hits, state = intersections(a, b, epsilon)
    if hits:
        return 0., hits, state
    if a["geometry_type"] == "RECTANGLE" or b["geometry_type"] == "RECTANGLE":
        values = [geometry_distance(x, y, epsilon)[0] for x in _parts(a) for y in _parts(b)]
        return min(values), hits, state
    candidates = [nearest(q, b)[0] for q in geometry_points(a)]
    candidates.extend(nearest(q, a)[0] for q in geometry_points(b))
    for arc, other in ((a, b), (b, a)):
        if arc["geometry_type"] != "CIRCULAR_ARC":
            continue
        p = arc["native"]["parameters"]
        if other["geometry_type"] == "LINE":
            x, y = geometry_points(other)
            d = (y-x)/np.linalg.norm(y-x)
            normal = np.array([-d[1], d[0]])
            for sign in (-1, 1):
                q = np.asarray(p["center"])+sign*p["radius"]*normal
                if _on_arc(q, p):
                    candidates.append(nearest(q, other)[0])
        else:
            d = np.asarray(other["native"]["parameters"]["center"])-p["center"]
            if np.linalg.norm(d):
                d /= np.linalg.norm(d)
                for sign in (-1, 1):
                    q = np.asarray(p["center"])+sign*p["radius"]*d
                    if _on_arc(q, p):
                        candidates.append(nearest(q, other)[0])
    return min(candidates), hits, state


def containment(frame: dict[str, Any], model: dict[str, Any], tolerance: float) -> dict[str, Any] | None:
    if frame["geometry_type"] != "RECTANGLE":
        return None
    corners = geometry_points(frame)
    origin = corners[0]
    axes = [corners[i]-origin for i in (1, 3)]
    lengths = [float(np.linalg.norm(d)) for d in axes]
    spans = [projection(model, d/length, origin) for d, length in zip(axes, lengths)]
    margins = [value for span, length in zip(spans, lengths) for value in (span[0], length-span[1])]
    return {"contained": min(margins) >= -tolerance, "signed_margins_native": margins,
            "normalized_min_margin": min(margins)/min(lengths),
            "normalization_length_native": min(lengths),
            "basis": "EXACT_ORIENTED_MODEL_SUPPORT_EXTREMA_NOT_AXIS_ALIGNED_BBOX"}


def _size(model: dict[str, Any]) -> float:
    p = model["native"]["parameters"]
    return float(p["length"] if model["geometry_type"] == "LINE" else p["radius"]
                 if model["geometry_type"] == "CIRCULAR_ARC" else max(p["width"], p["height"]))


def leaf_view(leaf: dict[str, Any], boundary_side: int | None = None) -> dict[str, Any]:
    if leaf["geometry_type"] == "LINE" and boundary_side is None:
        return leaf
    if leaf["geometry_type"] != "RECTANGLE" or boundary_side not in range(4):
        raise ValueError("A rectangular leaf requires an explicit observed boundary side index.")
    points = geometry_points(leaf)
    return {"geometry_type": "LINE", "native": {"parameters": {
        "start": points[boundary_side], "end": points[(boundary_side+1) % 4]}}}


def arc_leaf_features(arc: dict[str, Any], leaf: dict[str, Any],
                      boundary_side: int | None = None) -> dict[str, Any]:
    p = arc["native"]["parameters"]
    radius = float(p["radius"])
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Arc features require a finite positive radius.")
    view = leaf_view(leaf, boundary_side)
    points = geometry_points(view)
    if np.linalg.norm(points[1]-points[0]) <= 0:
        raise ValueError("Arc features require a nondegenerate leaf.")
    distances = np.linalg.norm(points-p["center"], axis=1)
    pivot_index = int(np.argmin(distances))
    pivot, other = points[pivot_index], points[1-pivot_index]
    ends = geometry_points(arc)
    index = int(np.argmin(np.linalg.norm(ends-other, axis=1)))
    leaf_direction = other-pivot
    radial = ends[index]-p["center"]
    return {
        "normalization_length_native": radius, "normalization_basis": "ARC_RADIUS_NATIVE_PIXEL",
        "leaf_canonical_geometry_type": leaf["geometry_type"], "leaf_boundary_side_index": boundary_side,
        "leaf_thickness_over_radius": float(np.linalg.norm(
            geometry_points(leaf)[(boundary_side+2) % 4]-geometry_points(leaf)[(boundary_side+1) % 4])/radius)
        if boundary_side is not None else None,
        "leaf_pivot_endpoint_native": pivot.tolist(), "leaf_other_endpoint_native": other.tolist(),
        "nearest_arc_endpoint_index": index,
        "length_ratio": float(np.linalg.norm(leaf_direction)/radius),
        "pivot_error": float(distances[pivot_index]/radius),
        "arc_endpoint_error": float(np.linalg.norm(other-ends[index])/radius),
        "center_to_leaf_geometry_over_radius": nearest(p["center"], view)[0]/radius,
        "arc_endpoint_to_leaf_geometry_over_radius": min(nearest(q, view)[0] for q in ends)/radius,
        "radial_angle_error_degrees": relative_angle(leaf_direction, radial),
        "sweep_degrees": abs(p["signed_sweep_degrees"]),
        "signed_sweep_degrees": p["signed_sweep_degrees"],
        "rotation_direction": p["rotation_direction"],
        "handed_leaf_to_other_arc_endpoint_sine": _cross(
            leaf_direction/np.linalg.norm(leaf_direction), (ends[1-index]-p["center"])/radius),
        "arc_normalized_fitting_residual": arc["native"]["errors"]["normalized_rms"],
    }


class SpatialIndex:
    """Same bbox grid strategy as the retained source-edge intersection index."""

    def __init__(self, models: dict[str, dict[str, Any]], cell: float):
        self.boxes = {gid: geometry_bbox(g) for gid, g in models.items()}
        self.cell = cell
        self.grid: dict[tuple[int, int], set[str]] = defaultdict(set)
        for gid, box in self.boxes.items():
            for key in self._cells(box):
                self.grid[key].add(gid)

    def _cells(self, box: Any):
        x1, y1, x2, y2 = np.floor(np.asarray(box)/self.cell).astype(int)
        return ((x, y) for x in range(x1, x2+1) for y in range(y1, y2+1))

    def query(self, box: Any, allowed: set[str]) -> list[str]:
        neighbors = {gid for key in self._cells(box) for gid in self.grid.get(key, ()) if gid in allowed}
        return sorted(gid for gid in neighbors if all((
            self.boxes[gid][0] <= box[2], self.boxes[gid][2] >= box[0],
            self.boxes[gid][1] <= box[3], self.boxes[gid][3] >= box[1])))


def _expanded(box: Any, amount: float) -> np.ndarray:
    return np.asarray(box)+np.array([-amount, -amount, amount, amount])


class CompositeAnalysis:
    def __init__(self, canonical: dict[str, Any]):
        if canonical["version"] != RULE["canonical_version"]:
            raise ValueError("Composite analysis requires unchanged canonicalization 1.1.")
        self.frame = canonical["frame"]
        self.models = {g["canonical_geometry_id"]: g for g in canonical["geometries"]}
        if len(self.models) != len(canonical["geometries"]) or any(
                g["frame_id"] != self.frame["frame_id"] for g in self.models.values()):
            raise ValueError("Duplicate models or mixed coordinate frames.")
        self.epsilon = RULE["numerical_epsilon_pdf_pt"]*self.frame["render_scale"]
        for g in self.models.values():
            if not math.isfinite(_size(g)) or _size(g) <= self.epsilon:
                raise ValueError("Canonical model has a degenerate characteristic length.")
        self.index = SpatialIndex(self.models, RULE["index_cell_pdf_pt"]*self.frame["render_scale"])
        self.relations: dict[tuple[str, str], dict[str, Any]] = {}
        self.node_ids: dict[str, set[int]] = defaultdict(set)
        edge_nodes = {}
        self.edge_contacts: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        topology = canonical["topology"]
        edge_models: dict[str, list[str]] = defaultdict(list)
        for gid, g in self.models.items():
            for eid in g["source_edge_ids"]:
                edge_models[eid].append(gid)
        for edge in topology["source_edges"]:
            edge_nodes[edge["id"]] = edge["endpoint_node_ids"]
        for gid, g in self.models.items():
            self.node_ids[gid].update(n for eid in g["source_edge_ids"] for n in edge_nodes[eid])
        endpoint_nodes = {i: node["id"] for node in topology["endpoint_nodes"]
                          for i in node["source_endpoint_indices"]}
        primitive_models = canonical["source_primitive_to_canonical_ids"]
        offset = 2*len(topology["source_edges"])
        for i, end in enumerate(topology.get("curve_endpoint_sources_after_edge_endpoints", [])):
            for gid in primitive_models[end["primitive_id"]]:
                self.node_ids[gid].add(endpoint_nodes[offset+i])
        for contact in topology["straight_edge_contacts"]:
            a, b = contact["edge_ids"]
            for x in edge_models[a]:
                for y in edge_models[b]:
                    if x != y:
                        self.edge_contacts[x].append((y, contact))

    def relation(self, first: str, second: str) -> dict[str, Any]:
        key = tuple(sorted((first, second)))
        if key in self.relations:
            return self.relations[key]
        a, b = (self.models[gid] for gid in key)
        points_a, points_b = geometry_points(a), geometry_points(b)
        distance, hits, state = geometry_distance(a, b, self.epsilon)
        characteristic = min(_size(a), _size(b))
        pa, pb = set(a["source_primitive_ids"]), set(b["source_primitive_ids"])
        evidence = [c for gid, c in self.edge_contacts.get(key[0], []) if gid == key[1]]
        record = {
            "relationship_id": _id(self.frame["frame_id"]+":relation:", [RULE["version"], key]),
            "canonical_geometry_ids": list(key), "unit": "NATIVE_PIXEL",
            "endpoint_to_endpoint_distance": float(np.linalg.norm(
                points_a[:, None]-points_b[None], axis=2).min()),
            "a_endpoint_to_b_geometry": [nearest(q, b)[0] for q in points_a],
            "b_endpoint_to_a_geometry": [nearest(q, a)[0] for q in points_b],
            "minimum_geometry_distance": distance, "normalized_gap": distance/characteristic,
            "normalization_length_native": characteristic,
            "normalization_basis": "MIN_LINE_LENGTH_ARC_RADIUS_OR_RECTANGLE_MAX_EDGE",
            "intersection_points_native": hits, "intersection_state": state,
            "model_contact_within_existing_tolerance": distance <= RULE["contact_tolerance_native_px"],
            "shared_source_endpoint_node_ids": sorted(self.node_ids[key[0]] & self.node_ids[key[1]]),
            "source_straight_edge_contact_records": evidence,
            "shared_source_primitive_ids": sorted(pa & pb),
            "shared_source_edge_ids": sorted(set(a["source_edge_ids"]) & set(b["source_edge_ids"])),
            "same_primitive_support": pa == pb,
            "a_contains_b": containment(a, b, self.epsilon),
            "b_contains_a": containment(b, a, self.epsilon),
            "linear_relation": None,
            "contact_is_physical_connection": False,
        }
        if a["geometry_type"] == b["geometry_type"] == "LINE":
            def line(g):
                p = g["native"]["parameters"]
                return {"id": g["canonical_geometry_id"], "points": [p["start"], p["end"]],
                        "length_native_px": p["length"],
                        "direction_degrees_mod_180": p["orientation_degrees"]}
            observed = line_relations([line(a), line(b)], [0, 0], float("inf"), float("inf"))
            angle = relative_angle(points_a[1]-points_a[0], points_b[1]-points_b[0])
            direction = (points_a[1]-points_a[0])/_size(a)
            normal = np.array([-direction[1], direction[0]])
            orthogonal_distances = np.abs((points_b-points_a[0])@normal)
            projected = sorted(((points_b-points_a[0])@direction).tolist())
            overlap = max(0., min(_size(a), projected[1])-max(0., projected[0]))
            record["linear_relation"] = {
                "relative_angle_degrees": angle,
                "parallel_angle_error_degrees": angle, "orthogonal_angle_error_degrees": 90-angle,
                "parallel": angle <= RULE["parallel_angle_degrees"],
                "orthogonal": 90-angle <= RULE["parallel_angle_degrees"],
                "collinear_within_existing_tolerance": bool(
                    angle <= RULE["parallel_angle_degrees"] and
                    orthogonal_distances.max() <= RULE["contact_tolerance_native_px"]),
                "orthogonal_endpoint_distances_native": orthogonal_distances.tolist(),
                "projection_overlap_native": overlap,
                "projection_overlap_ratio_longer": overlap/max(_size(a), _size(b)),
                "projection_gap_native": max(0., max(0., projected[0])-min(_size(a), projected[1])),
                "existing_parallel_measurement": observed["parallel_pairs"][0] if observed["parallel_pairs"] else None,
            }
        self.relations[key] = record
        return record

    def analyze_scope(self, canonical_scope: dict[str, Any], anchor_radius: float) -> dict[str, Any]:
        if not math.isfinite(anchor_radius) or anchor_radius <= 0:
            raise ValueError("A finite positive Anchor radius is required.")
        complete = set(canonical_scope["complete_support_canonical_ids"])
        partial = set(canonical_scope["partial_support_canonical_ids"])
        if not complete | partial <= self.models.keys() or complete & partial:
            raise ValueError("Invalid complete/partial canonical scope.")
        eligible = {gid for gid in complete if not self.models[gid]["source_context_flags"]}
        lines = {gid for gid in eligible if self.models[gid]["geometry_type"] == "LINE"}
        arcs = sorted(gid for gid in eligible if self.models[gid]["geometry_type"] == "CIRCULAR_ARC")
        rectangles = {gid for gid in eligible if self.models[gid]["geometry_type"] == "RECTANGLE"}
        long_lines = {gid for gid in lines if _size(self.models[gid]) >= anchor_radius}
        tol = RULE["contact_tolerance_native_px"]
        patterns, edge_ids = [], set()

        def relation(a, b):
            r = self.relation(a, b)
            edge_ids.add(r["relationship_id"])
            return r

        def emit(kind, members, roles, features, records, reasons):
            members = sorted(set(members))
            patterns.append({
                "pattern_hypothesis": kind, "constituent_canonical_geometry_ids": members,
                "roles": roles, "normalized_feature_vector": features,
                "geometric_relationship_ids": sorted(set(records)),
                "support_status": "PARTIAL" if reasons else "COMPLETE_GEOMETRIC_SUPPORT_NOT_OBJECT",
                "leaf_boundary_side_index": features.get("leaf_boundary_side_index"),
                "unresolved_reasons": reasons, "grounded_object_id": None,
            })

        for aid in arcs:
            arc = self.models[aid]
            p = arc["native"]["parameters"]
            center = np.asarray(p["center"])
            nearby = self.index.query(_expanded([*center, *center], tol), lines | rectangles)
            leaves = []
            for gid in nearby:
                sides = range(4) if gid in rectangles else [None]
                for side in sides:
                    view = leaf_view(self.models[gid], side)
                    if nearest(center, view)[0] <= tol and min(
                            nearest(q, view)[0] for q in geometry_points(arc)) <= tol:
                        leaves.append((gid, side, view))
            if not leaves:
                emit("ARC_ONLY_PARTIAL", [aid], {"arc": [aid]}, {
                    "sweep_degrees": abs(p["signed_sweep_degrees"]),
                    "signed_sweep_degrees": p["signed_sweep_degrees"],
                    "arc_normalized_fitting_residual": arc["native"]["errors"]["normalized_rms"],
                }, [], ["NO_RADIAL_LEAF_IN_COMPLETE_LOCAL_SUPPORT"])
            for lid, side, view in leaves:
                features = arc_leaf_features(arc, self.models[lid], side)
                rr = relation(aid, lid)
                features["arc_leaf_gap_over_radius"] = geometry_distance(arc, view, self.epsilon)[0]/p["radius"]
                features["arc_leaf_full_model_gap_over_radius"] = rr["minimum_geometry_distance"]/p["radius"]
                frames, frame_features = [], []
                source_leaf = set(self.models[lid]["source_edge_ids"])
                for fid in self.index.query(_expanded([*center, *center], tol), lines | rectangles):
                    if fid == lid or source_leaf & set(self.models[fid]["source_edge_ids"]):
                        continue
                    frame = self.models[fid]
                    gap = nearest(center, frame)[0]
                    if gap > tol:
                        continue
                    frames.append(fid)
                    record = relation(aid, fid)
                    leaf_record = relation(lid, fid)
                    frame_features.append({
                        "canonical_geometry_id": fid, "pivot_to_frame_over_arc_radius": gap/p["radius"],
                        "frame_leaf_relative_angle_degrees": relative_angle(
                            geometry_points(frame)[1]-geometry_points(frame)[0],
                            geometry_points(view)[1]-geometry_points(view)[0]),
                        "relationship_ids": [record["relationship_id"], leaf_record["relationship_id"]],
                    })
                features["pivot_frame_context"] = frame_features
                emit("RADIAL_ARC_LEAF", [aid, lid, *frames], {"arc": [aid], "leaf": [lid], "pivot_context": frames},
                     features, [rr["relationship_id"], *[r for f in frame_features for r in f["relationship_ids"]]],
                     [] if frames else ["NO_PIVOT_FRAME_CONTACT_EVIDENCE"])

        ordered = sorted(long_lines)
        position = {gid: i for i, gid in enumerate(ordered)}
        parallel_pairs, pair_records = [], []
        for gid in ordered:
            for other in self.index.query(_expanded(self.index.boxes[gid], anchor_radius), long_lines):
                if other <= gid:
                    continue
                r = relation(gid, other)
                linear = r["linear_relation"]
                measured = linear["existing_parallel_measurement"]
                if measured and (RULE["parallel_gap_min_native_px"] <= measured["normal_gap_native_px"] <= anchor_radius
                                 and measured["overlap_fraction_of_longer_segment"] >= RULE["parallel_overlap_min"]):
                    parallel_pairs.append((position[gid], position[other]))
                    pair_records.append(r)
        for component in _components(len(ordered), parallel_pairs):
            if len(component) < 2:
                continue
            rails = [ordered[i] for i in component]
            railset = set(rails)
            box = bounds([q for gid in rails for q in geometry_points(self.models[gid])])
            connectors: dict[str, list[str]] = defaultdict(list)
            for rid in rails:
                d = np.diff(geometry_points(self.models[rid]), axis=0)[0]
                for gid in self.index.query(_expanded(self.index.boxes[rid], tol), lines-railset):
                    e = np.diff(geometry_points(self.models[gid]), axis=0)[0]
                    if 90-relative_angle(d, e) > RULE["parallel_angle_degrees"]:
                        continue
                    if relation(rid, gid)["model_contact_within_existing_tolerance"]:
                        connectors[gid].append(rid)
            panels = []
            for gid in self.index.query(_expanded(box, tol), rectangles):
                frame = self.models[gid]
                contained = [rid for rid in rails if containment(frame, self.models[rid], tol)["contained"]]
                aligned = relative_angle(np.diff(geometry_points(frame), axis=0)[0],
                                         np.diff(geometry_points(self.models[rails[0]]), axis=0)[0])
                if contained or min(aligned, 90-aligned) <= RULE["parallel_angle_degrees"]:
                    panels.append({"canonical_geometry_id": gid, "contained_rail_ids": contained,
                                   "axis_alignment_error_degrees": min(aligned, 90-aligned),
                                   "width_to_height_ratio": frame["native"]["parameters"]["width"]/
                                   frame["native"]["parameters"]["height"]})
            feature = parallel_features([self.models[gid] for gid in rails])
            feature["orthogonal_connectors"] = dict(connectors)
            feature["rectangle_context"] = panels
            feature["function_discrimination"] = "WINDOW_SLIDING_GRILLE_WALL_DIMENSION_FURNITURE_UNRESOLVED"
            records = [r["relationship_id"] for r in pair_records if set(r["canonical_geometry_ids"]) <= railset]
            records.extend(relation(rid, gid)["relationship_id"] for gid, attached in connectors.items() for rid in attached)
            records.extend(relation(rid, p["canonical_geometry_id"])["relationship_id"] for p in panels for rid in rails)
            emit("PARALLEL_ASSEMBLY", [*rails, *connectors, *[p["canonical_geometry_id"] for p in panels]],
                 {"rails": rails, "orthogonal_context": sorted(connectors),
                  "rectangle_context": [p["canonical_geometry_id"] for p in panels]},
                 feature, records, ["ARCHITECTURAL_FUNCTION_UNRESOLVED"])

        for rid in sorted(rectangles):
            rectangle = self.models[rid]
            p = rectangle["native"]["parameters"]
            inside = [gid for gid in self.index.query(self.index.boxes[rid], lines)
                      if not set(rectangle["source_edge_ids"]) & set(self.models[gid]["source_edge_ids"])
                      and containment(rectangle, self.models[gid], self.epsilon)["contained"]]
            records = [relation(rid, gid)["relationship_id"] for gid in inside]
            corners = geometry_points(rectangle)
            axes = [(corners[i]-corners[0])/np.linalg.norm(corners[i]-corners[0]) for i in (1, 3)]
            axes_lengths = [np.linalg.norm(corners[i]-corners[0]) for i in (1, 3)]
            internal = []
            for gid in inside:
                midpoint = geometry_points(self.models[gid]).mean(axis=0)-corners[0]
                if all(self.epsilon < float(midpoint@d) < length-self.epsilon
                       for d, length in zip(axes, axes_lengths)):
                    internal.append(gid)
            groups = _components(len(internal), [
                (i, j) for i in range(len(internal)) for j in range(i+1, len(internal))
                if relative_angle(np.diff(geometry_points(self.models[internal[i]]), axis=0)[0],
                                  np.diff(geometry_points(self.models[internal[j]]), axis=0)[0])
                <= RULE["parallel_angle_degrees"]])
            repetition = [parallel_features([self.models[internal[i]] for i in group])
                          for group in groups if len(group) >= 2]
            emit("RECTANGULAR_ENCLOSURE", [rid, *inside], {"frame": [rid], "contained_lines": inside},
                 {"width_to_height_ratio": p["width"]/p["height"],
                  "normalized_closure_error": rectangle["native"]["errors"]["closure"]/max(p["width"], p["height"]),
                  "orthogonality_error_degrees": rectangle["native"]["errors"]["orthogonality_degrees"],
                  "strict_interior_line_ids": internal, "internal_parallel_groups": repetition,
                  "repetition_is_grille_confirmation": False},
                 records, ["ARCHITECTURAL_FUNCTION_UNRESOLVED"] if internal else
                 ["NO_STRICT_INTERNAL_LINE_SUPPORT", "ARCHITECTURAL_FUNCTION_UNRESOLVED"])
        return {"patterns": patterns, "relationship_ids": sorted(edge_ids),
                "complete_support_canonical_ids": sorted(complete), "partial_support_canonical_ids": sorted(partial),
                "context_excluded_from_combinations_ids": sorted(complete-eligible)}


def parallel_features(models: list[dict[str, Any]]) -> dict[str, Any]:
    if len(models) < 2:
        raise ValueError("Parallel observations require at least two lines.")
    longest = max(models, key=lambda g: (_size(g), g["canonical_geometry_id"]))
    a, b = geometry_points(longest)
    length = _size(longest)
    direction = (b-a)/length
    normal = np.array([-direction[1], direction[0]])
    offsets = sorted(float((geometry_points(g).mean(axis=0)-a)@normal) for g in models)
    intervals = np.diff(offsets)
    mean = float(intervals.mean())
    valid = mean > 0
    angles = [relative_angle(direction, np.diff(geometry_points(g), axis=0)[0]) for g in models]
    return {
        "line_count": len(models), "line_ids": sorted(g["canonical_geometry_id"] for g in models),
        "principal_direction_native": direction.tolist(),
        "principal_orientation_degrees": float(np.degrees(np.arctan2(*direction[::-1])) % 180),
        "normalization_length_native": length, "normalization_basis": "LONGEST_MEMBER_LINE_LENGTH",
        "length_ratios": sorted(_size(g)/length for g in models),
        "gap_intervals_over_longest_length": sorted((intervals/length).tolist()),
        "repetition_interval_ratios": sorted((intervals/mean).tolist()) if valid else None,
        "interval_variance_over_longest_length_squared": float(np.var(intervals)/length**2),
        "interval_coefficient_of_variation": float(np.std(intervals)/mean) if valid else None,
        "repetition_state": "MEASURED_NOT_CLASSIFIED" if len(intervals) >= 2 and valid else
        "ONLY_ONE_INTERVAL" if valid else "COINCIDENT_NORMAL_POSITIONS",
        "length_coefficient_of_variation": float(np.std([_size(g) for g in models])/
                                               np.mean([_size(g) for g in models])),
        "max_angle_from_principal_degrees": max(angles),
        "pairwise_parallelism_not_implied_by_transitive_group": True,
    }


def support_groups(patterns: list[dict[str, Any]]) -> dict[str, Any]:
    """Inverted support indices keep overlapping hypotheses instead of suppressing them."""
    by_primitive: dict[str, list[str]] = defaultdict(list)
    identical_models: dict[tuple, list[str]] = defaultdict(list)
    identical_support: dict[tuple, list[str]] = defaultdict(list)
    for p in patterns:
        pid = p["composite_pattern_id"]
        identical_models[tuple(p["constituent_canonical_geometry_ids"])].append(pid)
        identical_support[tuple(p["source_primitive_ids"])].append(pid)
        for primitive in p["source_primitive_ids"]:
            by_primitive[primitive].append(pid)
    pairs: Counter[tuple[str, str]] = Counter()
    for ids in by_primitive.values():
        pairs.update(combinations(sorted(ids), 2))
    model_groups = [ids for ids in identical_models.values() if len(ids) > 1]
    source_groups = [ids for ids in identical_support.values() if len(ids) > 1]
    same_models = {pair for ids in model_groups for pair in combinations(sorted(ids), 2)}
    same_source = {pair for ids in source_groups for pair in combinations(sorted(ids), 2)}
    return {
        "identical_constituent_model_groups": model_groups,
        "identical_primitive_support_groups": source_groups,
        "different_models_same_primitive_support_pair_count": len(same_source-same_models),
        "partially_shared_primitive_support_pair_count": len(pairs.keys()-same_source),
        "independent_pair_count": len(patterns)*(len(patterns)-1)//2-len(pairs),
        "shared_primitive_to_pattern_ids": {pid: ids for pid, ids in by_primitive.items() if len(ids) > 1},
        "shared_support_does_not_remove_candidates": True,
    }
