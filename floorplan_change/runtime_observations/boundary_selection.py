"""Same-frame evidence selection. No names, roles, CAD labels or fixed coordinates."""
from collections import Counter, defaultdict
import math
import re

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, polygonize
from shapely.strtree import STRtree


RULES = {
    "version": "structural-boundary-layer/1",
    "contact_tolerance_to_modal_stroke": 1.0,
    "contact_tolerance_to_boundary_stroke": .5,
    "cap_min_stroke_to_boundary_stroke": .5,
    "contour_numerical_precision_to_modal_stroke": .25,
    "contour_source_support_buffer_to_precision": 1.5,
    "contour_pair_inside_area_fraction": .90,
    "contour_source_coverage_policy": "Promote contour-only support only when the union covers the whole original edge, within twice the numerical source buffer; partial incidental overlaps remain ambiguous.",
    "contour_mean_width_to_pair_width_min": .50,
    "contour_mean_width_to_pair_width_max": 1.50,
    "numeric_epsilon": 1e-7,
    "pair_proposal_source": "Frozen Stage 1 parallel-pair baseline; not rerun or tuned.",
    "selected_requires": "An observed parallel pair with an actual end cap, or a source-supported closed wall-piece contour containing a parallel proposal; original support only.",
    "cap_requires": "One original segment whose endpoints match the two side endpoints, in either direction.",
    "symbol_frame_policy": "Exact review-candidate rectangle source item; exclude provisionally unless external structural contact creates a conflict.",
    "opening_policy": "Exact source-item membership preserves role ambiguity; no portal/passability inference.",
    "cad_policy": "Support/conflict audit and ambiguity recovery only; CAD cannot promote a selected boundary.",
    "new_geometry": False,
    "contour_geometry_use": "Auxiliary evidence only; snap is numerical, output always original-source intervals.",
    "room_polygons": False,
    "circulation": False,
}


def visible_stroke(segment):
    return (segment["path_type"] in ("s", "fs") and segment["stroke_px"] > 0
            and segment.get("stroke_color") is not None
            and (segment.get("stroke_opacity") if segment.get("stroke_opacity") is not None else 1) > 0)


def modal_stroke(segments):
    # Path-level frequency, not vertex count: outlined text cannot overwhelm the statistic.
    paths = {s["path_id"]: s for s in segments if visible_stroke(s)}
    counts = Counter(round(s["stroke_px"], 6) for s in paths.values())
    return counts.most_common(1)[0][0] if counts else None


def frame_rectangle_item(symbol, frame_id):
    if not symbol["review_candidate"] or symbol["kind"] != "SPACE_NAME":
        return None
    match = re.fullmatch(re.escape(frame_id) + r":pdf_path:(\d+):rectangle:(\d+)", symbol["observation_id"])
    return (int(match[1]), int(match[2])) if match else None


def item_key(segment):
    _, path, item, edge = segment["id"].split(":")
    return int(path), int(item)


def interval_in_pair(segment, pair, epsilon):
    """Clip a real supporting segment to the observed pair overlap; never extend it."""
    axis = 0 if pair["axis"] == "H" else 1
    a, b = np.asarray(segment["points"], float)
    delta = b[axis] - a[axis]
    if abs(delta) <= epsilon:
        return None
    t = sorted(((pair["start"]-a[axis])/delta, (pair["end"]-a[axis])/delta))
    lo, hi = max(0., t[0]), min(1., t[1])
    return [lo, hi] if hi-lo > epsilon else None


def endpoint_cap_matches(points, cap_points, tolerance):
    p, q = np.asarray(points, float), np.asarray(cap_points, float)
    return min(max(np.linalg.norm(p[0]-q[0]), np.linalg.norm(p[1]-q[1])),
               max(np.linalg.norm(p[0]-q[1]), np.linalg.norm(p[1]-q[0]))) <= tolerance


def line_parts(shape):
    if shape.is_empty:
        return []
    if shape.geom_type == "LineString":
        return [shape]
    return [line for child in getattr(shape, "geoms", []) for line in line_parts(child)]


def supported_contours(eligible, geometry, review_items, conflicts, modal, frame_id):
    """Reuse the earlier boundary experiment's sub-stroke numerical polygonization principle.

    These are wall-piece contour hypotheses, not room polygons. Snapped contours
    are never exported as replacement boundaries or used to close source gaps.
    """
    if not geometry["pairs"]:
        return [], [], {}
    minimum_stroke = min(min(p["boundary_stroke_px"]) for p in geometry["pairs"])
    support = [s for s in eligible if s["stroke_px"] >= minimum_stroke
               and item_key(s) not in review_items and s["id"] not in conflicts]
    if not support:
        return [], [], {}
    lines = [LineString(s["points"]) for s in support]
    tree = STRtree(lines)
    original = unary_union(lines)
    precision = modal * RULES["contour_numerical_precision_to_modal_stroke"]
    tolerance = precision * RULES["contour_source_support_buffer_to_precision"]
    source_support_area = original.buffer(tolerance)
    pair_shapes = [Polygon(pair["polygon"]) for pair in geometry["pairs"]]
    pair_tree = STRtree(pair_shapes)
    # Keep source scope coordinate-covariant: numerical grid anchored to the observed bounds.
    from shapely.affinity import translate
    origin = original.bounds[:2]
    snapped = translate(set_precision(translate(original, xoff=-origin[0], yoff=-origin[1]), precision),
                        xoff=origin[0], yoff=origin[1])
    contours = sorted(polygonize(unary_union(snapped)), key=lambda p: (*p.bounds, p.area))
    records, rejected, intervals = [], [], defaultdict(list)
    for index, face in enumerate(contours):
        cid = f"{frame_id}:source_contour:{index:04d}"
        mean_width = 2*face.area/max(face.length, 1e-12)
        unsupported = face.boundary.difference(source_support_area).length
        supported_pairs = []
        if unsupported <= RULES["numeric_epsilon"]:
            face_support_area = face.buffer(tolerance)
            for pair_index in sorted(pair_tree.query(face_support_area)):
                pair = geometry["pairs"][int(pair_index)]
                if any(sid in conflicts for sid in pair["source_segment_ids"]):
                    continue
                strip = pair_shapes[int(pair_index)]
                if strip.area <= 0:
                    continue
                ratio = mean_width / pair["thickness_px"]
                if not RULES["contour_mean_width_to_pair_width_min"] <= ratio <= RULES["contour_mean_width_to_pair_width_max"]:
                    continue
                if strip.intersection(face_support_area).area / strip.area >= RULES["contour_pair_inside_area_fraction"]:
                    supported_pairs.append(pair["candidate_id"])
        if not supported_pairs:
            rejected.append({"contour_id": cid, "area_native_px_sq": face.area, "mean_width_proxy_native_px": mean_width,
                             "unsupported_boundary_length_native_px": unsupported,
                             "reason": "NO_MATCHING_PARALLEL_STRIP_OR_SOURCE_CONTOUR_SUPPORT"})
            continue
        source_intervals = []
        for raw_index in tree.query(face.boundary.buffer(tolerance)):
            segment, line = support[int(raw_index)], lines[int(raw_index)]
            for part in line_parts(line.intersection(face.boundary.buffer(tolerance))):
                # Suppress only tiny perpendicular contact stubs; actual short cap segments survive.
                if part.length <= tolerance*4:
                    continue
                t0, t1 = sorted((line.project(Point(part.coords[0]), normalized=True),
                                 line.project(Point(part.coords[-1]), normalized=True)))
                intervals[segment["id"]].append(([t0, t1], cid))
                source_intervals.append({"source_id": segment["id"], "interval": [t0, t1]})
        records.append({"contour_id": cid, "supporting_pair_ids": supported_pairs,
                        "source_intervals": source_intervals, "mean_width_proxy_native_px": mean_width,
                        "unsupported_boundary_length_native_px": unsupported, "numerical_precision_native_px": precision,
                        "snapped_geometry_exported_as_boundary": False, "is_room_polygon": False})
    return records, rejected, dict(intervals)


def select_layer(frame, raw, geometry, symbols, cad, openings):
    epsilon = RULES["numeric_epsilon"]
    fid = frame["frame_id"]
    if any(not s["canonical_source_id"].startswith(fid + ":") for s in raw):
        raise ValueError("Cross-frame source geometry is forbidden.")
    by_id = {s["id"]: s for s in raw}
    by_canonical = {s["canonical_source_id"]: s for s in raw}
    review_symbol_items = {key for symbol in symbols if (key := frame_rectangle_item(symbol, fid)) is not None}
    role_conflict_sources = {by_canonical[item["source_id"]]["id"] for family in openings["families"]
                             for item in family["raw_source_items"] if item["type"] == "LINE" and item["source_id"] in by_canonical}
    role_conflict_sources.update(by_canonical[sid]["id"] for h in cad["guide_hypotheses"]
                                 for sid in h["nonblocking_source_segment_ids"] if sid in by_canonical)
    eligible = [s for s in raw if visible_stroke(s) and np.linalg.norm(np.diff(s["points"], axis=0)) > epsilon]
    shapes = [LineString(s["points"]) for s in eligible]
    tree = STRtree(shapes)
    modal = modal_stroke(raw)
    if modal is None:
        raise ValueError("No visible stroked-line channel; do not invent a boundary layer.")
    cap_intervals = defaultdict(list)
    selected_intervals = defaultdict(list)
    evidence = defaultdict(lambda: defaultdict(set))
    pool = set()
    pair_records = []
    for pair in geometry["pairs"]:
        pid = pair["candidate_id"]
        sources = pair["source_segment_ids"]
        if not set(sources) <= by_id.keys():
            raise ValueError("Missing original source in frozen pair proposal.")
        pool.update(sources)
        for sid in sources:
            evidence[sid]["parallel_pair_ids"].add(pid)
        tolerance = max(modal * RULES["contact_tolerance_to_modal_stroke"],
                        min(pair["boundary_stroke_px"]) * RULES["contact_tolerance_to_boundary_stroke"])
        ends = []
        for end in (0, 1):
            span = [pair["boundaries"][0][end], pair["boundaries"][1][end]]
            support = []
            for index in tree.query(LineString(span).buffer(tolerance)):
                segment = eligible[int(index)]
                if segment["id"] in sources:
                    continue
                if segment["stroke_px"] < min(pair["boundary_stroke_px"]) * RULES["cap_min_stroke_to_boundary_stroke"]:
                    continue
                if endpoint_cap_matches(segment["points"], span, tolerance):
                    support.append(segment["id"])
            ends.append(support)
        caps = sorted(set(ends[0] + ends[1]))
        conflicted = [sid for sid in sources + caps if item_key(by_id[sid]) in review_symbol_items or sid in role_conflict_sources]
        supported = bool(caps) and not conflicted
        # A capped pair whose source also supports a label/opening remains an alternative.
        for sid in caps:
            pool.add(sid)
            evidence[sid]["observed_cap_for_pair_ids"].add(pid)
        if supported:
            for sid in sources:
                interval = interval_in_pair(by_id[sid], pair, epsilon)
                if interval:
                    selected_intervals[sid].append((interval, pid))
            for sid in caps:
                pool.add(sid)
                cap_intervals[sid].append(([0., 1.], pid))
                evidence[sid]["observed_cap_for_pair_ids"].add(pid)
        pair_records.append({"candidate_id": pid, "end_cap_source_ids": ends,
                             "contact_tolerance_native_px": tolerance,
                             "role_conflict_source_ids": conflicted,
                             "status": "OBSERVED_PARALLEL_SIDES_AND_CAP" if supported else "ROLE_CONFLICT_AMBIGUOUS" if caps and conflicted else "PARALLEL_ONLY_AMBIGUOUS",
                             "physical_wall_confirmed": False})
    contours, contour_rejections, contour_intervals = supported_contours(
        eligible, geometry, review_symbol_items, role_conflict_sources, modal, fid)
    contour_source_coverage = []
    for sid, intervals in contour_intervals.items():
        pool.add(sid)
        evidence[sid]["observed_contour_ids"].update(cid for interval, cid in intervals)
        merged = []
        for (lo, hi), _ in sorted(intervals):
            if merged and lo <= merged[-1][1] + epsilon:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        length = LineString(by_id[sid]["points"]).length
        supported_length = length * sum(hi-lo for lo, hi in merged)
        tolerance = modal * RULES["contour_numerical_precision_to_modal_stroke"] * RULES["contour_source_support_buffer_to_precision"]
        whole_supported = length-supported_length <= 2*tolerance
        if whole_supported:
            selected_intervals[sid].extend(intervals)
        else:
            evidence[sid]["partial_contour_contact_only"].add("NOT_PROMOTED_WITHOUT_OTHER_STRUCTURAL_SUPPORT")
        contour_source_coverage.append({"source_id": sid, "original_length_native_px": length,
                                       "contour_supported_length_native_px": supported_length,
                                       "whole_source_supported_with_numerical_tolerance": whole_supported})
    # Preserve whole source-quad companions, including short end faces, when a side was proposed.
    items = defaultdict(list)
    for s in eligible:
        items[item_key(s)].append(s)
    for key in {item_key(by_id[sid]) for sid in list(pool)}:
        ss = items[key]
        if len(ss) == 4 and {int(s["id"].rsplit(":", 1)[1]) for s in ss} == {0, 1, 2, 3}:
            for s in ss:
                pool.add(s["id"])
                evidence[s["id"]]["source_quad_companion"].add(f"pdf_path:{key[0]}:item:{key[1]}")
    # Existing CAD metadata never decides selection, but its candidates are not silently lost.
    for s in cad["selected"]:
        if s["source_segment_id"] not in by_canonical:
            raise ValueError("CAD source does not resolve to original geometry.")
        sid = by_canonical[s["source_segment_id"]]["id"]
        pool.add(sid)
        evidence[sid]["cad_candidate_ids"].add(s["boundary_id"])
    for h in cad["guide_hypotheses"]:
        for canonical in h["nonblocking_source_segment_ids"]:
            sid = by_canonical[canonical]["id"]
            evidence[sid]["guide_hypothesis_ids"].add(h["opening_guide_group_id"])
    for family in openings["families"]:
        for item in family["raw_source_items"]:
            if item["type"] == "LINE":
                segment = by_canonical.get(item["source_id"])
                if segment is None:
                    raise ValueError("Opening source does not resolve to original geometry.")
                pool.add(segment["id"])
                evidence[segment["id"]]["opening_role_family_ids"].add(family["family_id"])
    symbol_items = {}
    for symbol in symbols:
        key = frame_rectangle_item(symbol, fid)
        if key is not None:
            symbol_items[key] = symbol["observation_id"]
    # Retain short/thin context at supported endpoints without calling it a wall.
    support_seed = set(selected_intervals) | set(cap_intervals)
    for sid in sorted(support_seed):
        seed = by_id[sid]
        tolerance = max(modal, seed["stroke_px"] * .5)
        for endpoint in seed["points"]:
            for index in tree.query(Point(endpoint).buffer(tolerance)):
                segment = eligible[int(index)]
                if shapes[int(index)].distance(Point(endpoint)) <= tolerance:
                    pool.add(segment["id"])
                    evidence[segment["id"]]["touches_supported_source_ids"].add(sid)
    # An exact label-frame item may still conflict with an external structural contact.
    symbol_conflicts = {}
    for key, symbol_id in symbol_items.items():
        outside = set()
        for segment in items.get(key, []):
            for endpoint in segment["points"]:
                for index in tree.query(Point(endpoint).buffer(modal)):
                    other = eligible[int(index)]
                    if (item_key(other) != key and other["id"] in support_seed
                            and shapes[int(index)].distance(Point(endpoint)) <= modal):
                        outside.add(other["id"])
        symbol_conflicts[key] = sorted(outside)
    records = []
    for sid in sorted(pool):
        s = by_id[sid]
        ev = {k: sorted(v) for k, v in evidence[sid].items()}
        intervals = selected_intervals[sid] + cap_intervals[sid]
        cuts = sorted({0., 1.} | {round(t, 12) for interval, _ in intervals for t in interval})
        key = item_key(s)
        if key in symbol_items:
            ev["symbol_frame_observation_ids"] = [symbol_items[key]]
            ev["external_structural_contacts"] = symbol_conflicts[key]
        for lo, hi in zip(cuts, cuts[1:]):
            if hi-lo <= epsilon:
                continue
            mid = (lo+hi)/2
            supporting = sorted({pid for interval, pid in intervals if interval[0]-epsilon <= mid <= interval[1]+epsilon})
            reasons = []
            if key in symbol_items and not symbol_conflicts[key]:
                status = "EXCLUDED_SYMBOL_FRAME"
                reasons.append("EXACT_REVIEW_SYMBOL_SOURCE_ITEM_WITHOUT_EXTERNAL_STRUCTURAL_CONTACT")
            elif key in symbol_items:
                status = "AMBIGUOUS"
                reasons.append("SYMBOL_FRAME_AND_EXTERNAL_STRUCTURAL_CONTACT_CONFLICT")
            elif ev.get("opening_role_family_ids") or ev.get("guide_hypothesis_ids"):
                status = "AMBIGUOUS"
                reasons.append("OPENING_OR_GUIDE_ROLE_NOT_RESOLVED")
            elif supporting and visible_stroke(s):
                status = "SELECTED"
                reasons.append("OBSERVED_PARALLEL_BOUNDARIES_WITH_CAP_OR_SOURCE_CONTOUR_SUPPORT")
            else:
                status = "AMBIGUOUS"
                reasons.append("INSUFFICIENT_OR_CONFLICTING_STRUCTURAL_ROLE_SUPPORT")
            a, b = np.asarray(s["points"], float)
            points = [list(a + lo*(b-a)), list(a + hi*(b-a))]
            records.append({"boundary_id": f"{s['canonical_source_id']}:part:{len(records):05d}",
                            "source_id": s["canonical_source_id"], "legacy_source_id": sid,
                            "source_interval": [lo, hi], "points_native": points,
                            "status": status, "reasons": reasons, "evidence": ev,
                            "supporting_structure_ids_for_this_part": supporting,
                            "stroke_width_native_px": s["stroke_px"], "source_layer_hint": s.get("layer", ""),
                            "physical_boundary_confirmed": False, "new_or_gap_closing_geometry": False})
    counts = Counter(r["status"] for r in records)
    lengths = {status: float(sum(LineString(r["points_native"]).length for r in records if r["status"] == status)) for status in counts}
    return {"version": RULES["version"], "frame": frame, "rules": RULES, "modal_stroke_native_px": modal,
            "records": records, "pair_evidence": pair_records, "observed_contours": contours,
            "contour_rejections": contour_rejections,
            "contour_source_coverage": contour_source_coverage,
            "summary": {"raw_source_edges": len(raw), "paint_type_edge_counts": dict(Counter(s["path_type"] for s in raw)),
                        "positive_visible_stroke_edges": len(eligible), "candidate_source_edges": len(pool),
                        "raw_sources_outside_candidate_scope": len(raw)-len(pool), "status_piece_counts": dict(counts),
                        "status_source_counts": {s: len({r["source_id"] for r in records if r["status"] == s}) for s in counts},
                        "source_length_sum_native_px_by_status": lengths,
                        "legacy_pair_count": len(pair_records),
                        "pairs_with_original_cap_support": sum(p["status"] == "OBSERVED_PARALLEL_SIDES_AND_CAP" for p in pair_records),
                        "observed_wall_piece_contours": len(contours),
                        "room_polygons_created": 0, "circulation_generated": False,
                        "candidate_scope_is_complete_building_boundary": False},
            "unknown_scope": "All remaining original observations stay in the hashed Stage 1 raw source file. Fill-only/no-width geometry is not declared nonstructural or erased.",
            "layer_use": "SELECTED is source-supported structural candidate, not a confirmed barrier. AMBIGUOUS must remain available as alternatives.",
            "cross_drawing_geometry_used": False, "user_review": "PENDING"}
