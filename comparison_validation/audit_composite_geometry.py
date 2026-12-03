"""Independently check saved model/relationship/support records and focused diagnostics."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import json
import math
from pathlib import Path

import numpy as np

from comparison_validation.run_composite_geometry import (
    CANONICAL, ROOT, SOURCE, load, semantic_observation,
)
from comparison_validation.run_symbol_guided_geometry import _sha, _write
from floorplan_change.composite_geometry import (
    arc_leaf_features, geometry_distance, geometry_points, parallel_features, projection,
)
from floorplan_change.symbol_guided_geometry import _id


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _transform(model, matrix, scale, shift):
    result = deepcopy(model)
    p = result["native"]["parameters"]
    original = model["native"]["parameters"]
    for key in ("start", "end", "center"):
        if key in p:
            p[key] = (np.asarray(p[key])@matrix.T*scale+shift).tolist()
    for key in ("corners", "source_corners"):
        if key in p:
            p[key] = (np.asarray(p[key])@matrix.T*scale+shift).tolist()
    for key in ("length", "radius", "width", "height"):
        if key in p:
            p[key] *= scale
    if model["geometry_type"] == "CIRCULAR_ARC":
        end = geometry_points(model)[0]@matrix.T*scale+shift
        d = end-p["center"]
        p["start_angle_degrees"] = float(np.degrees(np.arctan2(*d[::-1])) % 360)
        p["signed_sweep_degrees"] = original["signed_sweep_degrees"]*math.copysign(1, np.linalg.det(matrix))
        p["rotation_direction"] = "CLOCKWISE_Y_DOWN" if p["signed_sweep_degrees"] >= 0 else "COUNTERCLOCKWISE_Y_DOWN"
    return result


def transform_audit(arc, leaf, rails, boundary_side=None):
    baseline = arc_leaf_features(arc, leaf, boundary_side)
    parallel = parallel_features(rails) if len(rails) >= 2 else None
    records = []
    for degrees, scale, reflected, shift in (
            (0, 1, False, [1e7, -2e7]), (37, 1, False, [0, 0]),
            (0, 3, False, [0, 0]), (0, 1, True, [0, 0]),
            (123, .25, True, [1e5, -2e5])):
        a = math.radians(degrees)
        matrix = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        if reflected:
            matrix = matrix@np.diag([-1, 1])
        transformed = [_transform(g, matrix, scale, np.asarray(shift)) for g in (arc, leaf)]
        measured = arc_leaf_features(*transformed, boundary_side)
        deltas = {key: abs(measured[key]-baseline[key]) for key in (
            "length_ratio", "pivot_error", "arc_endpoint_error", "radial_angle_error_degrees",
            "sweep_degrees", "arc_normalized_fitting_residual")}
        sign = -1 if reflected else 1
        deltas["signed_sweep_covariance"] = abs(measured["signed_sweep_degrees"]-sign*baseline["signed_sweep_degrees"])
        deltas["handedness_covariance"] = abs(measured["handed_leaf_to_other_arc_endpoint_sine"]-
                                             sign*baseline["handed_leaf_to_other_arc_endpoint_sine"])
        gap = geometry_distance(arc, leaf, 1e-7)[0]
        deltas["gap_scale_covariance"] = abs(geometry_distance(*transformed, 1e-7*scale)[0]/scale-gap)
        if parallel is not None:
            feature = parallel_features([_transform(g, matrix, scale, np.asarray(shift)) for g in rails])
            deltas["parallel_length_ratios"] = float(np.max(np.abs(
                np.asarray(feature["length_ratios"])-parallel["length_ratios"])))
            deltas["parallel_gap_ratios"] = float(np.max(np.abs(
                np.asarray(feature["gap_intervals_over_longest_length"])-parallel["gap_intervals_over_longest_length"])))
        _require(max(deltas.values()) < 1e-5, "A transformed real model has inconsistent relative features.")
        records.append({"rotation_degrees": degrees, "uniform_scale": scale, "reflection": reflected,
                        "translation": shift, "absolute_feature_deltas": deltas})
    return records


def factorize(patterns, scopes):
    """Share arc context without identifying different leaf alternatives as duplicates."""
    groups = {}
    member_group = {}
    for p in patterns.values():
        kind = p["pattern_hypothesis"]
        key = (kind, tuple(p["roles"]["arc"])) if kind in ("RADIAL_ARC_LEAF", "ARC_ONLY_PARTIAL") else (
            kind, p["structural_pattern_id"])
        family = _id(p["frame_id"]+":factorized:", key)
        if family not in groups:
            groups[family] = {
                "factorized_family_id": family, "frame_id": p["frame_id"], "pattern_hypothesis": kind,
                "shared_arc_model_ids": p["roles"].get("arc", []),
                "alternative_pattern_ids": [], "grounded_object_id": None,
                "alternatives_are_not_identical_candidates_or_objects": True,
            }
        groups[family]["alternative_pattern_ids"].append(p["composite_pattern_id"])
        member_group[p["composite_pattern_id"]] = family
    _require(sum(len(g["alternative_pattern_ids"]) for g in groups.values()) == len(patterns),
             "Lossy alternative factorization.")
    ranges = [{
        "anchor_observation_id": s["anchor_observation_id"], "marker": s["marker"],
        "radius_multiplier": s["radius_multiplier"], "atomic_pattern_alternatives": len(s["composite_pattern_ids"]),
        "factorized_family_ids": sorted({member_group[pid] for pid in s["composite_pattern_ids"]}),
        "factorized_family_count": len({member_group[pid] for pid in s["composite_pattern_ids"]}),
    } for s in scopes]
    return {
        "method": "ARC_CENTERED_LOSSLESS_ALTERNATIVE_REFERENCE_FACTORIZATION_NO_FILTERING",
        "families": list(groups.values()), "scopes": ranges,
        "atomic_alternatives_preserved": len(patterns), "factorized_families": len(groups),
        "candidate_accuracy_improvement": "NOT_ESTABLISHED",
    }


def assembly_measurements(patterns, models):
    results = []
    for p in patterns.values():
        if p["pattern_hypothesis"] != "PARALLEL_ASSEMBLY":
            continue
        feature = p["normalized_feature_vector"]
        direction = np.asarray(feature["principal_direction_native"])
        length = feature["normalization_length_native"]
        rails = p["roles"]["rails"]
        origin = geometry_points(models[rails[0]])[0]
        panels = p["roles"]["rectangle_context"]
        pairs = []
        for i, first in enumerate(panels):
            for second in panels[i+1:]:
                a, b = models[first], models[second]
                span_a, span_b = projection(a, direction, origin), projection(b, direction, origin)
                overlap = max(0., min(span_a[1], span_b[1])-max(span_a[0], span_b[0]))
                denominator = max(span_a[1]-span_a[0], span_b[1]-span_b[0])
                pairs.append({
                    "rectangle_ids": [first, second],
                    "relative_center_over_rail_length": (
                        (np.asarray(b["native"]["parameters"]["center"])-a["native"]["parameters"]["center"])/length).tolist(),
                    "projected_overlap_over_longer_rectangle_projection": overlap/denominator if denominator > 0 else None,
                    "projection_gap_over_rail_length": max(0., max(span_a[0], span_b[0])-min(span_a[1], span_b[1]))/length,
                    "normalization_length_native": length, "normalization_basis": "LONGEST_RAIL",
                    "shared_primitive_ids": sorted(set(a["source_primitive_ids"]) & set(b["source_primitive_ids"])),
                    "rectangles_are_door_panels": "UNRESOLVED",
                })
        results.append({
            "composite_pattern_id": p["composite_pattern_id"],
            "panel_position_and_overlap_observations": pairs,
            "orthogonal_context_connection_counts": {gid: len(ids) for gid, ids in feature["orthogonal_connectors"].items()},
            "connection_at_rail_endpoints": "SEE_RELATIONSHIP_ENDPOINT_TO_GEOMETRY_DISTANCES_NOT_ASSUMED",
            "rail_repetition": {key: value for key, value in feature.items() if key.startswith(("interval_", "repetition_"))},
            "function": "WINDOW_SLIDING_DOOR_GRILLE_AND_NONOPENING_ALTERNATIVES_NOT_SEPARATED",
        })
    return results


def audit(output: Path):
    verification = load(output / "verification.json")
    for path, digest in verification["protected_sha256"].items():
        _require(_sha(Path(path)) == digest, f"Protected input changed: {path}")
    for path, digest in verification["implementation_sha256"].items():
        _require(_sha(ROOT / path) == digest, f"Analysis implementation changed after execution: {path}")
    for path, digest in verification["result_sha256"].items():
        _require(_sha(output / path) == digest, f"A generated result changed before audit: {path}")
    report, diagnostics = {}, {}
    with (output / "range_summary.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for name in ("84a-reference", "84a-target"):
        original = load(SOURCE / name / "geometry_parsing.json")
        canonical = load(CANONICAL / name / "canonical_geometry.json")
        result = load(output / name / "composite_geometry.json")
        models = {g["canonical_geometry_id"]: g for g in canonical["geometries"]}
        nodes = {n["canonical_geometry_id"]: n for n in result["nodes"]}
        patterns = {p["composite_pattern_id"]: p for p in result["composite_patterns"]}
        relations = {r["relationship_id"]: r for r in result["relationships"]}
        _require(len(nodes) == len(result["nodes"]) and nodes.keys() == models.keys(), "Canonical Node loss/duplication.")
        _require(result["frame"] == canonical["frame"] == original["frame"], "Coordinate metadata changed.")
        _require(len(patterns) == len(result["composite_patterns"]), "Duplicate output pattern IDs.")
        _require(len(relations) == len(result["relationships"]), "Duplicate relationship IDs.")
        for gid, node in nodes.items():
            model = models[gid]
            _require(node["bounding_geometry_native"]["parameters"] == model["native"]["parameters"]
                     and node["native_fitting_error"] == model["native"]["errors"]
                     and node["pdf_page"] == model["pdf_page"]
                     and node["source_context_flags"] == model["source_context_flags"]
                     and node["source_primitive_ids"] == model["source_primitive_ids"],
                     "A canonical model parameter, error, flag, or source was altered.")
        max_endpoint_delta = max_feature_delta = 0.
        original_contacts = {json.dumps(c, sort_keys=True) for c in canonical["topology"]["straight_edge_contacts"]}
        for record in relations.values():
            a, b = [models[gid] for gid in record["canonical_geometry_ids"]]
            pa, pb = geometry_points(a), geometry_points(b)
            distance = min(float(np.linalg.norm(x-y)) for x in pa for y in pb)
            max_endpoint_delta = max(max_endpoint_delta, abs(distance-record["endpoint_to_endpoint_distance"]))
            _require(sorted(set(a["source_primitive_ids"]) & set(b["source_primitive_ids"])) ==
                     record["shared_source_primitive_ids"], "Incorrect shared source evidence.")
            _require(all(json.dumps(c, sort_keys=True) in original_contacts
                         for c in record["source_straight_edge_contact_records"]), "Fabricated source contact.")
            _require(record["minimum_geometry_distance"] >= 0 and
                     record["contact_is_physical_connection"] is False, "Invalid gap or physical-link claim.")
            _require(abs(record["normalized_gap"]*record["normalization_length_native"]-
                         record["minimum_geometry_distance"]) < 1e-8, "Invalid normalized gap denominator.")
        anchor_index = {a["anchor"]["observation_id"]: a for a in original["anchors"]}
        for a in result["anchors"]:
            old = anchor_index[a["anchor"]["observation_id"]]
            _require(a["anchor"] == old["anchor"] and a["anchor_source_symbol"] == old["anchor_source_symbol"],
                     "Recognition, geometry, ontology reference, or original observation changed.")
        scope_index = {(s["observation_id"], s["radius_multiplier"]): s for s in canonical["scopes"]}
        for scope in result["scopes"]:
            old = scope_index[(scope["anchor_observation_id"], scope["radius_multiplier"])]
            complete = set(old["complete_support_canonical_ids"])
            _require(set(scope["complete_support_canonical_ids"]) == complete
                     and set(scope["partial_support_canonical_ids"]) == set(old["partial_support_canonical_ids"]),
                     "Range membership changed.")
            _require(set(scope["relationship_ids"]) <= relations.keys(), "Dangling relationship reference.")
            for pid in scope["composite_pattern_ids"]:
                p = patterns[pid]
                _require(set(p["constituent_canonical_geometry_ids"]) <= complete, "Out-of-scope component joined.")
                _require(scope["anchor_observation_id"] == p["anchor_observation_id"], "Mixed anchors.")
                _require(scope["radius_multiplier"] in p["range_memberships"], "Missing discovery range.")
        for p in patterns.values():
            gids = p["constituent_canonical_geometry_ids"]
            _require(p["grounded_object_id"] is None, "A pattern has been grounded.")
            _require(set(p["geometric_relationship_ids"]) <= relations.keys(), "Dangling pattern relationship.")
            _require(p["source_primitive_ids"] == sorted({pid for gid in gids for pid in models[gid]["source_primitive_ids"]}),
                     "Constituent support was lost or invented.")
            _require(p["source_path_ids"] == sorted({pid for gid in gids for pid in models[gid]["source_path_ids"]}),
                     "Constituent paths were lost or invented.")
            _require((output / name / p["individual_image"]).is_file(), "Missing individual pattern visualization.")
            if p["pattern_hypothesis"] != "RADIAL_ARC_LEAF":
                continue
            arc, leaf = [models[p["roles"][role][0]] for role in ("arc", "leaf")]
            center = np.asarray(arc["native"]["parameters"]["center"])
            radius = arc["native"]["parameters"]["radius"]
            points = geometry_points(leaf)
            if p["leaf_boundary_side_index"] is not None:
                side = p["leaf_boundary_side_index"]
                points = points[[side, (side+1) % 4]]
            distances = np.linalg.norm(points-center, axis=1)
            pivot = int(np.argmin(distances))
            other = points[1-pivot]
            ends = geometry_points(arc)
            expected = {
                "length_ratio": float(np.linalg.norm(points[1]-points[0])/radius),
                "pivot_error": float(distances[pivot]/radius),
                "arc_endpoint_error": float(np.linalg.norm(ends-other, axis=1).min()/radius),
            }
            max_feature_delta = max(max_feature_delta, *(abs(p["normalized_feature_vector"][key]-value)
                                                        for key, value in expected.items()))
            anchor = deepcopy(anchor_index[p["anchor_observation_id"]]["anchor"])
            anchor["candidate"] = "UNREGISTERED/999"
            anchor["ontology_candidate"] = None
            counterfactual = semantic_observation(p, anchor)
            _require(not counterfactual["removes_or_ranks_candidate"], "Code context can filter patterns.")
        _require(max_endpoint_delta < 1e-8 and max_feature_delta < 1e-10, "Independent distance check failed.")
        factorized = factorize(patterns, result["scopes"])
        _write(output / name / "factorized_patterns.json", factorized)
        _write(output / name / "parallel_assembly_measurements.json", assembly_measurements(patterns, models))
        counts = Counter(p["pattern_hypothesis"] for p in patterns.values())
        local_rows = [r for r in rows if r["drawing"] == name]
        _require(len(local_rows) == 54, "Missing range summary rows.")
        diagnostic = {"complex_areas": {}, "c4_polyline_arc": None}
        for marker in ("C9", "C10"):
            item = next(a for a in original["anchors"] if a["anchor"]["visualization_marker"] == marker)
            old = item["ranges"][-1]
            scope = next(s for s in result["scopes"] if s["marker"] == marker and s["radius_multiplier"] == 8)
            legacy_arcs = [original["vectors"]["primitives"][pid] for c in old["candidates"]
                           if c["motif"] == "ARC_AND_RADIAL_LEAF" for pid in c["source_vector_ids"]
                           if original["vectors"]["primitives"][pid]["kind"] == "c"]
            radius = item["anchor"]["geometry"]["native"]["radius"]
            selected = [patterns[pid] for pid in scope["composite_pattern_ids"]]
            diagnostic["complex_areas"][marker] = {
                "legacy_motifs": len(old["candidates"]),
                "legacy_kind_counts": dict(Counter(c["motif"] for c in old["candidates"])),
                "legacy_arc_references": len(legacy_arcs),
                "legacy_unique_arc_primitives": len({p["id"] for p in legacy_arcs}),
                "legacy_arc_radius_below_anchor_radius_count": sum(p["arc_fit"]["radius"] < radius for p in legacy_arcs),
                "legacy_curve_path_count": len({p["path_id"] for p in legacy_arcs}),
                "new_pattern_count": len(selected),
                "new_counts": dict(Counter(p["pattern_hypothesis"] for p in selected)),
                "new_unique_arc_model_count": len({gid for p in selected for gid in p["roles"].get("arc", [])}),
                "source_support_overlap": {k: v for k, v in scope["shared_support"].items()
                                           if not k.endswith("ids") and not k.endswith("groups")},
                "small_arcs_are_not_automatically_text": True,
            }
        if name == "84a-target":
            arc = next(g for g in models.values() if g["geometry_type"] == "CIRCULAR_ARC" and
                       g["method"] == "CONNECTED_POLYLINE_CIRCLE_FIT" and
                       any(pid.endswith(":pdf_path:17525") for pid in g["source_path_ids"]))
            item = next(a for a in result["anchors"] if a["anchor"]["visualization_marker"] == "C4")
            radial = [patterns[pid] for pid in item["composite_pattern_ids"]
                      if patterns[pid]["roles"].get("arc") == [arc["canonical_geometry_id"]]]
            diagnostic["c4_polyline_arc"] = {
                "canonical_geometry_id": arc["canonical_geometry_id"],
                "original_source_primitive_ids": arc["source_primitive_ids"],
                "source_edge_count": len(arc["source_edge_ids"]),
                "representational_method": arc["method"],
                "c4_pattern_observations": radial,
                "not_used_in_candidate_generation": True,
            }
            paired = next(p for p in radial if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF")
            leaf = models[paired["roles"]["leaf"][0]]
            bundle = next(p for p in patterns.values() if p["pattern_hypothesis"] == "PARALLEL_ASSEMBLY"
                          and len(p["roles"]["rails"]) >= 3)
            report["actual_model_transform_checks"] = transform_audit(
                arc, leaf, [models[gid] for gid in bundle["roles"]["rails"]], paired["leaf_boundary_side_index"])
        _write(output / name / "focused_diagnostics.json", diagnostic)
        report[name] = {
            "canonical_nodes_checked": len(nodes), "relationships_checked": len(relations),
            "patterns_checked": len(patterns), "pattern_counts": dict(counts),
            "anchor_observations_and_source_symbols_unchanged": len(result["anchors"]),
            "scopes_checked": len(result["scopes"]),
            "max_endpoint_distance_recalculation_delta": max_endpoint_delta,
            "max_independent_radial_feature_delta": max_feature_delta,
            "all_constituent_source_references_valid": True,
            "all_pattern_images_present": True, "grounding_performed": False,
            "lossless_factorized_families": factorized["factorized_families"],
        }
        diagnostics[name] = diagnostic
    _write(output / "mathematical_audit.json", report)
    verification["status"] = "NUMERICAL_SUPPORT_AUDIT_PASSED_VISUAL_REVIEW_PENDING"
    verification["auditor_sha256"] = _sha(Path(__file__))
    verification["result_sha256"] = {str(p.relative_to(output)): _sha(p) for p in output.rglob("*")
                                      if p.is_file() and p.name != "verification.json"}
    (output / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2, allow_nan=False),
                                               encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if isinstance(v, dict)}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "comparison_validation" / "composite_geometric_pattern_analysis_v1")
    audit(parser.parse_args().output.resolve())
