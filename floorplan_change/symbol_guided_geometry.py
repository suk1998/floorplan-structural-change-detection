"""Experimental, source-local vector motifs around existing circular anchors."""

from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import logging
import math
from typing import Any

import numpy as np
from numpy.polynomial import Polynomial

from backend.geometry.space_grounding_geometry import Settings, fit_arc, vector_observations
from comparison_validation.stage06_native_pdf.native_pdf import flatten_curve
from floorplan_change.coordinates import transform_points
from floorplan_change.unified_symbol_map import _transform


_SETTINGS = Settings()
RULE = {
    "version": "symbol_guided_geometric_parsing/1",
    "search_shape": "DISK", "radius_multipliers": [2, 4, 8],
    "coordinate_tolerance_native_px": 1e-6,
    "contact_tolerance_native_px": _SETTINGS.merge_tolerance_px,
    "parallel_angle_degrees": _SETTINGS.axial_angle_degrees,
    "parallel_overlap_min_fraction_of_longer_segment": _SETTINGS.min_overlap_ratio,
    "parallel_gap_min_native_px": _SETTINGS.min_pair_thickness_px,
    "parallel_gap_max_anchor_radii": 1,
    "motif_line_length_min_anchor_radii": 1,
    "arc_angle_range_degrees": [_SETTINGS.min_arc_angle, _SETTINGS.max_arc_angle],
    "arc_radial_rms_max_radius_ratio": _SETTINGS.arc_fit_error_ratio,
    "curve_display_flatten_tolerance_native_px": .25,
    "code_used_for_geometry_filtering": False,
    "weights_or_combined_score": None,
    "visibility": "PDF_PAINT_AND_CLIP_VISIBILITY_NOT_RECONSTRUCTED",
}


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if hasattr(value, "ul") and hasattr(value, "ll"):
        return [list(value.ul), list(value.ur), list(value.lr), list(value.ll)]
    if hasattr(value, "x") or hasattr(value, "x0"):
        return list(value)
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported PDF source value: {type(value)}")


def _id(prefix: str, values: Any) -> str:
    return prefix + hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:20]


def bounds(points: Any) -> list[float]:
    p = np.asarray(points, dtype=float)
    return [float(p[:, 0].min()), float(p[:, 1].min()),
            float(p[:, 0].max()), float(p[:, 1].max())]


def segment_nearest(point: Any, a: Any, b: Any) -> tuple[float, list[float]]:
    p, start, end = (np.asarray(v, dtype=float) for v in (point, a, b))
    d = end-start
    t = float(np.clip(np.dot(p-start, d)/np.dot(d, d), 0, 1)) if np.dot(d, d) else 0.
    q = start+t*d
    return float(np.linalg.norm(p-q)), q.tolist()


def _bezier(control: Any) -> list[Polynomial]:
    p = np.asarray(control, dtype=float)
    return [Polynomial([p[0, k], 3*(p[1, k]-p[0, k]),
                        3*(p[2, k]-2*p[1, k]+p[0, k]),
                        p[3, k]-3*p[2, k]+3*p[1, k]-p[0, k]]) for k in (0, 1)]


def _roots(poly: Polynomial) -> list[float]:
    scale = max(1., float(np.max(np.abs(poly.coef))))
    values = [float(np.clip(z.real, 0, 1)) for z in poly.roots()
              if abs(z.imag) < 1e-6 and -1e-8 <= z.real <= 1+1e-8
              and abs(poly(float(np.clip(z.real, 0, 1)))) <= 1e-10*scale]
    values.extend(t for t in (0., 1.) if abs(poly(t)) <= 1e-12*scale)
    roots = []
    for t in sorted(values):
        if not roots or abs(t-roots[-1]) > 1e-7:
            roots.append(t)
    return roots


def curve_nearest(point: Any, control: Any) -> tuple[float, list[float]]:
    x, y = _bezier(control)
    stationary = (x-point[0])*x.deriv()+(y-point[1])*y.deriv()
    candidates = [[float(x(t)), float(y(t))] for t in [0., 1., *_roots(stationary)]]
    distances = [float(np.linalg.norm(np.asarray(q)-point)) for q in candidates]
    index = int(np.argmin(distances))
    return distances[index], candidates[index]


def primitive_nearest(point: Any, primitive: dict[str, Any]) -> tuple[float, list[float]]:
    if primitive["kind"] == "c":
        return curve_nearest(point, primitive["control_native"])
    return min((segment_nearest(point, *line) for line in primitive["segments_native"]),
               key=lambda v: v[0])


def _inside(box: list[float], outer: list[float], tolerance: float = 1e-6) -> bool:
    return (outer[0]-tolerance <= box[0] <= box[2] <= outer[2]+tolerance and
            outer[1]-tolerance <= box[1] <= box[3] <= outer[3]+tolerance)


def extract_local_vectors(page: Any, frame: Any, unified: dict[str, Any]) -> dict[str, Any]:
    """Reuse existing extraction, retain full source paths, and index local primitives only."""
    metadata = json.loads(json.dumps(frame.metadata()))
    if metadata != unified["frame"] or frame.pdf_metadata is None:
        raise ValueError("PDF frame metadata must exactly match the unchanged unified map.")
    anchors = [o for o in unified["observations"] if o["kind"] == "CIRCULAR_CODE" and o["review_candidate"]]
    if not anchors:
        raise ValueError("No circular review anchors are available.")
    transform = frame.pdf_metadata.page_to_native
    existing = vector_observations(page, transform.matrix)
    segment_index: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for s in existing["segments"]:
        segment_index[(s["path_index"], int(s["id"].split(":")[-2]))].append(s)
    paths = page.get_drawings()
    circles = [o for o in unified["observations"] if o["kind"] == "CIRCULAR_CODE"]
    circle_paths = {int(o["observation_id"].split(":pdf_path:")[1].split(":")[0]) for o in circles}
    label_boxes = [o["geometry"]["native"]["bbox"] for o in unified["observations"]
                   if o["kind"] == "SPACE_NAME" and o["review_candidate"]]
    words = []
    for i, word in enumerate(page.get_text("words")):
        x1, y1, x2, y2 = word[:4]
        box = bounds(transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], transform))
        words.append({"id": f"{frame.frame_id}:pdf_word:{i}", "bbox_native": box,
                      "source_word": jsonable(word)})
    centers = np.array([a["geometry"]["native"]["center"] for a in anchors])
    radii = np.array([a["geometry"]["native"]["radius"]*8 for a in anchors])
    selected, source_paths = {}, {}
    for pi, path in enumerate(paths):
        for ii, item in enumerate(path["items"]):
            kind = item[0]
            pid = f"{frame.frame_id}:pdf_path:{pi}:item:{ii}"
            if kind == "c":
                control = transform_points([list(p) for p in item[1:]], transform).tolist()
                box = bounds(control)
                lines = []
            elif kind in ("l", "qu", "re"):
                segments = segment_index[(pi, ii)]
                if not segments:
                    raise ValueError(f"Existing vector extractor omitted a line primitive: {pid}")
                lines = [s["points"] for s in segments]
                box = bounds(np.asarray(lines).reshape(-1, 2))
                control = None
            else:
                raise ValueError(f"Unsupported original PDF primitive: {kind}")
            delta = np.maximum(np.maximum(np.array(box[:2])-centers, centers-np.array(box[2:])), 0)
            near = np.flatnonzero(np.linalg.norm(delta, axis=1) <= radii)
            if not len(near):
                continue
            primitive = {
                "id": pid, "path_id": f"{frame.frame_id}:pdf_path:{pi}",
                "path_index": pi, "item_index": ii, "kind": kind, "bbox_native": box,
                "segments_native": lines, "control_native": control,
                "existing_segment_ids": [frame.frame_id+":"+s["id"] for s in segment_index.get((pi, ii), [])],
                "source_item_pdf_page": jsonable(item),
            }
            if not any(primitive_nearest(centers[j], primitive)[0] <= radii[j]+1e-6 for j in near):
                continue
            flags = []
            if pi in circle_paths:
                flags.append("EXISTING_CIRCULAR_FRAME_PATH")
            elif any(_inside(box, o["geometry"]["native"]["bbox"],
                             float(path.get("width") or 0)*frame.render_scale/2+1e-6) for o in circles):
                flags.append("WHOLLY_INSIDE_EXISTING_CIRCULAR_ANNOTATION_FRAME")
            if any(_inside(box, b) for b in label_boxes):
                flags.append("SPACE_LABEL_FRAME_OR_INTERIOR")
            contained_words = [w["id"] for w in words if _inside(box, w["bbox_native"])]
            if contained_words:
                flags.append("PDF_WORD_BOX_CONTAINMENT")
            stroked = path.get("color") is not None and float(path.get("stroke_opacity", 1) or 0) > 0
            if not stroked:
                flags.append("NONSTROKED_FILL_OUTLINE_POSSIBLE_TEXT_HATCH_OR_SOLID")
            primitive["context_flags"] = flags
            primitive["contained_word_ids"] = contained_words
            primitive["candidate_support_eligible"] = not flags
            if kind == "c":
                primitive["display_polyline_native"] = flatten_curve(control)
                primitive["arc_fit"] = fit_arc(control)
            selected[pid] = primitive
            source_paths[primitive["path_id"]] = jsonable(path)
    return {
        "frame": metadata, "source_paths": source_paths, "primitives": selected,
        "pdf_words": words, "existing_vector_summary": jsonable(existing["summary"]),
        "selection": "UNION_OF_36_OR_18_LOCAL_8R_DISKS_NOT_FULL_PAGE_OBJECT_DETECTION",
        "rule": deepcopy(RULE),
    }


def _line_features(primitives: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for p in primitives:
        if not p["candidate_support_eligible"]:
            continue
        for i, line in enumerate(p["segments_native"]):
            a, b = np.asarray(line, dtype=float)
            delta = b-a
            result.append({"id": p["id"]+f":edge:{i}", "primitive_id": p["id"],
                           "points": line, "length_native_px": float(np.linalg.norm(delta)),
                           "direction_degrees_mod_180": float(math.degrees(math.atan2(delta[1], delta[0])) % 180)})
    return result


def _components(n: int, pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in pairs:
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def line_relations(lines: list[dict[str, Any]], center: Any, search_radius: float,
                   anchor_radius: float) -> dict[str, Any]:
    """Orientation-independent local contacts and parallel intervals; no wall parsing."""
    parallel, contacts = [], []
    contact_pairs, parallel_pairs = [], []
    tol = RULE["contact_tolerance_native_px"]
    for i, a in enumerate(lines):
        aa, ab = np.asarray(a["points"], dtype=float)
        d = ab-aa
        for j in range(i+1, len(lines)):
            b = lines[j]
            ba, bb = np.asarray(b["points"], dtype=float)
            e = bb-ba
            distances = [segment_nearest(p, *line) for p, line in
                         ((aa, (ba, bb)), (ab, (ba, bb)), (ba, (aa, ab)), (bb, (aa, ab)))]
            closest = min(distances, key=lambda v: v[0])
            cross = float(d[0]*e[1]-d[1]*e[0])
            intersection = None
            if abs(cross) > 1e-9:
                delta = ba-aa
                t = (delta[0]*e[1]-delta[1]*e[0])/cross
                u = (delta[0]*d[1]-delta[1]*d[0])/cross
                if 0 <= t <= 1 and 0 <= u <= 1:
                    intersection = (aa+t*d).tolist()
            q = intersection if intersection is not None else closest[1]
            if (intersection is not None or closest[0] <= tol) and np.linalg.norm(np.asarray(q)-center) <= search_radius:
                contacts.append({"line_ids": [a["id"], b["id"]], "point_native": q,
                                 "kind": "INTERSECTION" if intersection is not None else "NEAR_CONTACT",
                                 "gap_native_px": 0. if intersection is not None else closest[0]})
                contact_pairs.append((i, j))
            angle = abs(a["direction_degrees_mod_180"]-b["direction_degrees_mod_180"])
            angle = min(angle, 180-angle)
            if angle > RULE["parallel_angle_degrees"]:
                continue
            direction = d/a["length_native_px"]
            normal = np.array([-direction[1], direction[0]])
            gap = abs(float(np.dot((ba+bb-aa-ab)/2, normal)))
            projection = sorted([float(np.dot(ba-aa, direction)), float(np.dot(bb-aa, direction))])
            overlap = max(0., min(a["length_native_px"], projection[1])-max(0., projection[0]))
            fraction = overlap/max(a["length_native_px"], b["length_native_px"])
            parallel.append({
                "line_ids": [a["id"], b["id"]], "angle_difference_degrees": angle,
                "normal_gap_native_px": gap,
                "shortest_segment_gap_native_px": 0. if intersection is not None else closest[0],
                "projected_overlap_native_px": overlap, "overlap_fraction_of_longer_segment": fraction,
            })
            if (RULE["parallel_gap_min_native_px"] <= gap <= anchor_radius and
                    fraction >= RULE["parallel_overlap_min_fraction_of_longer_segment"]):
                parallel_pairs.append((i, j))
    return {"parallel_pairs": parallel, "contacts": contacts,
            "connected_line_groups": [[lines[i]["id"] for i in g]
                                      for g in _components(len(lines), contact_pairs)],
            "parallel_bundles": [[lines[i]["id"] for i in g]
                                 for g in _components(len(lines), parallel_pairs) if len(g) >= 2]}


def curve_line_contacts(curve: dict[str, Any], lines: list[dict[str, Any]],
                        center: Any, radius: float) -> list[dict[str, Any]]:
    x, y = _bezier(curve["control_native"])
    result = []
    box = curve["bbox_native"]
    for line in lines:
        a, b = np.asarray(line["points"], dtype=float)
        if (min(a[0], b[0]) > box[2]+1e-6 or max(a[0], b[0]) < box[0]-1e-6 or
                min(a[1], b[1]) > box[3]+1e-6 or max(a[1], b[1]) < box[1]-1e-6):
            continue
        d = b-a
        equation = (x-a[0])*d[1]-(y-a[1])*d[0]
        for t in _roots(equation):
            q = np.array([x(t), y(t)])
            u = float(np.dot(q-a, d)/np.dot(d, d))
            if not -1e-8 <= u <= 1+1e-8 or np.linalg.norm(q-center) > radius:
                continue
            derivative = np.array([x.deriv()(t), y.deriv()(t)])
            denom = np.linalg.norm(derivative)*np.linalg.norm(d)
            sine = abs(float(derivative[0]*d[1]-derivative[1]*d[0]))/denom if denom else 1.
            result.append({"curve_id": curve["id"], "line_id": line["id"],
                           "point_native": q.tolist(), "curve_parameter": t,
                           "kind": "TANGENCY" if sine <= math.sin(math.radians(RULE["parallel_angle_degrees"]))
                           else "CURVE_LINE_INTERSECTION"})
    return result


def _candidate(kind: str, primitives: list[dict[str, Any]], lines: list[dict[str, Any]],
               anchor: dict[str, Any], features: dict[str, Any]) -> dict[str, Any]:
    box = bounds([q for p in primitives for q in
                  ([p["bbox_native"][:2], p["bbox_native"][2:]])])
    center = [(box[0]+box[2])/2, (box[1]+box[3])/2]
    origin = np.asarray(anchor["geometry"]["native"]["center"])
    radius = anchor["geometry"]["native"]["radius"]
    distance, nearest = min((primitive_nearest(origin, p) for p in primitives), key=lambda v: v[0])
    relative = (np.asarray(center)-origin).tolist()
    ids = sorted({p["id"] for p in primitives})
    return {
        "geometry_id": _id(anchor["frame_id"]+":geometry:", [kind, ids]),
        "status": "UNCONFIRMED_GEOMETRIC_OBJECT_CANDIDATE", "motif": kind,
        "architectural_possibilities": (["DOOR"] if kind == "ARC_AND_RADIAL_LEAF" else
                                        ["WINDOW", "SLIDING_DOOR", "GRILLE"]),
        "alternatives_not_excluded": ["WALL_BAND", "DIMENSION", "FURNITURE", "ANNOTATION"],
        "source_vector_ids": ids, "source_path_ids": sorted({p["path_id"] for p in primitives}),
        "bbox_native": box, "center_native": center, "line_measurements": deepcopy(lines),
        "anchor_relative_center_native": relative,
        "anchor_center_distance_native_px": float(np.linalg.norm(relative)),
        "anchor_geometry_shortest_distance_native_px": distance, "nearest_point_native": nearest,
        "anchor_center_distance_over_radius": float(np.linalg.norm(relative)/radius),
        "anchor_geometry_distance_over_radius": distance/radius,
        "distance_basis": "FULL_SOURCE_PRIMITIVE_SUPPORT_NOT_BBOX_OR_CLIPPED_ROI",
        "observed_features": features, "grounded_opening_id": None,
    }


def analyze_anchor(anchor: dict[str, Any], vectors: dict[str, Any]) -> dict[str, Any]:
    if anchor["frame_id"] != vectors["frame"]["frame_id"] or anchor["kind"] != "CIRCULAR_CODE" or not anchor["review_candidate"]:
        raise ValueError("Anchor must be a circular review observation from the same drawing.")
    center = np.asarray(anchor["geometry"]["native"]["center"])
    r = anchor["geometry"]["native"]["radius"]
    if not math.isfinite(r) or r <= 0 or not np.isfinite(center).all():
        raise ValueError("Anchor requires a finite center and positive radius.")
    nearby = []
    for p in vectors["primitives"].values():
        box = p["bbox_native"]
        delta = np.maximum(np.maximum(np.asarray(box[:2])-center, center-np.asarray(box[2:])), 0)
        if np.linalg.norm(delta) <= 8*r+1e-6:
            nearby.append((p, primitive_nearest(center, p)[0]))
    elements = [(p, d) for p, d in nearby if d <= 8*r+1e-6]
    results = []
    for multiplier in RULE["radius_multipliers"]:
        local = [p for p, distance in elements if distance <= multiplier*r+1e-6]
        lines = [l for l in _line_features(local) if l["length_native_px"] >= r]
        by_line = {l["id"]: l for l in lines}
        by_primitive = {p["id"]: p for p in local}
        relations = line_relations(lines, center, multiplier*r, r)
        candidates, curve_contacts = [], []
        for p in local:
            if not p["candidate_support_eligible"]:
                continue
            if p["kind"] in ("qu", "re") and max(p["bbox_native"][2]-p["bbox_native"][0],
                                                p["bbox_native"][3]-p["bbox_native"][1]) >= r:
                candidates.append(_candidate("RECTANGULAR_FRAME", [p],
                                             [l for l in lines if l["primitive_id"] == p["id"]],
                                             anchor, {"closed_quadrilateral": True}))
            if p["kind"] != "c":
                continue
            curve_contacts.extend(curve_line_contacts(p, lines, center, multiplier*r))
            arc = p["arc_fit"]
            low, high = RULE["arc_angle_range_degrees"]
            if not (low <= arc["angle_degrees"] <= high and arc["radius"] > 0 and
                    arc["radial_rms_px"] <= arc["radius"]*RULE["arc_radial_rms_max_radius_ratio"]):
                continue
            leaves = []
            hinge = np.asarray(arc["center"])
            for l in lines:
                for endpoint in arc["endpoints"]:
                    if (segment_nearest(hinge, *l["points"])[0] <= RULE["contact_tolerance_native_px"] and
                            segment_nearest(endpoint, *l["points"])[0] <= RULE["contact_tolerance_native_px"]):
                        leaves.append(l)
                        break
            if leaves:
                member_ids = {p["id"], *(l["primitive_id"] for l in leaves)}
                candidates.append(_candidate("ARC_AND_RADIAL_LEAF", [by_primitive[i] for i in sorted(member_ids)],
                                             leaves, anchor, {"arc_fit": arc, "radial_leaf_count": len(leaves)}))
        for bundle in relations["parallel_bundles"]:
            members = [by_line[i] for i in bundle]
            ids = sorted({l["primitive_id"] for l in members})
            candidates.append(_candidate("PARALLEL_TRACK_OR_GRILLE_BUNDLE",
                                         [by_primitive[i] for i in ids], members, anchor,
                                         {"parallel_line_count": len(members),
                                          "repetition_is_not_grille_confirmation": True}))
        unique = {c["geometry_id"]: c for c in candidates}
        results.append({
            "radius_multiplier": multiplier, "search_radius_native_px": multiplier*r,
            "element_ids": [p["id"] for p in local],
            "element_kind_counts": {k: sum(p["kind"] == k for p in local) for k in ("l", "c", "qu", "re")},
            "annotation_or_nonstroked_elements": sum(not p["candidate_support_eligible"] for p in local),
            "relationship_line_scope": "STROKED_NONANNOTATION_LINES_LENGTH_AT_LEAST_ONE_ANCHOR_RADIUS",
            "line_features": lines, **relations, "curve_line_contacts": curve_contacts,
            "candidates": list(unique.values()), "candidate_status": "MULTIPLE_CANDIDATES" if len(unique) > 1 else
            "ONE_UNCONFIRMED_CANDIDATE" if unique else "NO_CANDIDATE",
        })
    return {
        "anchor": deepcopy(anchor),
        "code_context_use": "RECORDED_ONLY_NOT_A_GEOMETRIC_FILTER_OR_RANKING",
        "ranges": results, "grounded_opening_id": None,
    }


def analyze_drawing(unified: dict[str, Any], frame: Any, page: Any) -> dict[str, Any]:
    vectors = extract_local_vectors(page, frame, unified)
    logging.getLogger(__name__).info("Extracted %s local primitives for %s",
                                    len(vectors["primitives"]), frame.role)
    _transform(unified["frame"])
    anchors = [o for o in unified["observations"] if o["kind"] == "CIRCULAR_CODE" and o["review_candidate"]]
    results = []
    for anchor in anchors:
        result = analyze_anchor(anchor, vectors)
        logging.getLogger(__name__).info("Analyzed %s %s", frame.role, anchor["visualization_marker"])
        circular = unified["source_maps"]["circular"]
        index = int(anchor["source"]["symbol_pointer"].split("/")[-1])
        original = circular["symbols"][index]
        if original["symbol_observation_id"] != anchor["observation_id"]:
            raise ValueError("Unified anchor source pointer resolves to another observation.")
        result["anchor_source_symbol"] = deepcopy(original)
        results.append(result)
    return {
        "version": RULE["version"], "status": "LOCAL_FEASIBILITY_NOT_GROUNDING",
        "frame": deepcopy(unified["frame"]), "rule": deepcopy(RULE),
        "vectors": vectors, "anchors": results,
    }
