"""Audit persisted joint mappings, experimental states, ranges and frozen references."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from comparison_validation.run_composite_geometry import ROOT, load
from comparison_validation.run_scale_aware_geometry import SOURCE
from comparison_validation.run_symbol_guided_geometry import _image, _sha, _write
from floorplan_change.scale_aware_geometry import RULE, experiments


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _jsonlines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _contact(distances, tolerance, epsilon):
    if tolerance <= epsilon:
        return "NUMERICALLY_UNRESOLVED"
    maximum = max(distances)
    if maximum > tolerance+epsilon:
        return "RELATION_INCONSISTENT"
    if any(tolerance-epsilon <= value <= tolerance+epsilon for value in distances):
        return "NUMERICALLY_UNRESOLVED"
    return "RETAINED"


def _joint_expected(records, tolerance, epsilon):
    labels = {r["mapping_id"]: _contact(
        [r["pivot_distance_native"], r["distal_distance_native"]], tolerance, epsilon) for r in records}
    passed = sorted(key for key, state in labels.items() if state == "RETAINED")
    boundary = sorted(key for key, state in labels.items() if state == "NUMERICALLY_UNRESOLVED")
    state = ("MULTIPLE_ALTERNATIVES" if len(passed) > 1 else "RETAINED" if passed else
             "NUMERICALLY_UNRESOLVED" if boundary else "RELATION_INCONSISTENT")
    return state, passed, boundary


def _audit_counts(row, members, pairs):
    key = row["experiment"]
    counts = Counter(pairs[c["joint_record_id"]]["experiments"][key]["status"]
                     if c["joint_record_id"] else "NOT_EVALUATED" for c in members)
    retained = counts["RETAINED"]+counts["MULTIPLE_ALTERNATIVES"]
    evaluated = retained+counts["RELATION_INCONSISTENT"]
    for column, value in (
            ("input_candidates", len(members)), ("retained", retained), ("evaluated", evaluated),
            ("relation_inconsistent", counts["RELATION_INCONSISTENT"]),
            ("numerically_unresolved", counts["NUMERICALLY_UNRESOLVED"]), ("not_evaluated", counts["NOT_EVALUATED"])):
        _require(int(row[column]) == value, f"Incorrect saved count: {column}")
    expected = retained/evaluated if evaluated else None
    _require(row["retention_rate_evaluated"] == "" if expected is None else
             abs(float(row["retention_rate_evaluated"])-expected) < 1e-14, "Incorrect retention denominator.")


def _review_sheets(output, retained):
    selected = defaultdict(list)
    for candidate in retained:
        selected[candidate["joint_record_id"]].append(candidate)
    entries = []
    for key, members in sorted(selected.items()):
        first = min(members, key=lambda c: (c["drawing"], c["visual_alias"]))
        source = SOURCE/first["drawing"]/"patterns"/(first["visual_alias"]+".png")
        _require(source.is_file(), "A retained candidate lost its original review image.")
        entries.append({"joint_record_id": key, "drawing": first["drawing"], "visual_alias": first["visual_alias"],
                        "atomic_candidate_ids": [c["composite_pattern_id"] for c in members],
                        "source_image": str(source), "source_image_sha256": _sha(source)})
    sheets = []
    for start in range(0, len(entries), 9):
        canvas = np.full((1200, 1440, 3), 255, np.uint8)
        for index, entry in enumerate(entries[start:start+9]):
            image = cv2.imdecode(np.fromfile(entry["source_image"], dtype=np.uint8), cv2.IMREAD_COLOR)
            _require(image is not None, "A retained review image cannot be decoded.")
            scale = min(470/image.shape[1], 350/image.shape[0])
            size = tuple(np.rint(np.asarray(image.shape[1::-1])*scale).astype(int))
            resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            x, y = index % 3*480, index//3*400
            cv2.putText(canvas, entry["drawing"]+" "+entry["visual_alias"],
                        (x+5, y+17), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
            cv2.putText(canvas, "E(display tau) PASS; NOT AN OBJECT LABEL",
                        (x+5, y+37), cv2.FONT_HERSHEY_SIMPLEX, .36, (0, 0, 0), 1)
            canvas[y+45:y+45+size[1], x+5:x+5+size[0]] = resized
        filename = f"retained-review-sheet-{start//9+1}.png"
        _image(output/filename, canvas)
        sheets.append(filename)
    _write(output/"retained_review_index.json", {
        "selection": "ALL_E_DISPLAY_TAU_RETAINED_ARC_LEAF_BOUNDARY_PAIRS_NOT_SEMANTIC_LABELS",
        "atomic_retained": len(retained), "unique_pairs": len(entries),
        "entries": entries, "sheets": sheets, "manual_review_complete": False})
    return {"atomic_retained": len(retained), "unique_pairs": len(entries), "sheets": sheets}


def audit(output):
    _require(not (output/"numerical_audit.json").exists(), "Do not overwrite a completed numerical audit.")
    verification = load(output/"verification.json")
    for name, digest in verification["protected_sha256"].items():
        _require(_sha(Path(name)) == digest, f"Frozen input changed: {name}")
    for name, digest in verification["implementation_sha256"].items():
        _require(_sha(ROOT/name) == digest, f"Implementation changed: {name}")
    for name, digest in verification["result_sha256"].items():
        _require(_sha(output/name) == digest, f"Study result changed before audit: {name}")
    range_rows = _rows(output/"range_summary.csv")
    feature_rows = _rows(output/"features.csv")
    all_retained, checks = [], {}
    max_distance_error = max_angle_error = 0.
    for drawing in ("84a-reference", "84a-target"):
        print("Auditing saved", drawing, flush=True)
        baseline = load(SOURCE/drawing/"composite_geometry.json")
        nodes = {n["canonical_geometry_id"]: n for n in baseline["nodes"]}
        patterns = {p["composite_pattern_id"]: p for p in baseline["composite_patterns"]}
        source_relations = {r["relationship_id"]: r for r in baseline["relationships"]}
        candidate_list = _jsonlines(output/drawing/"candidate_results.jsonl")
        candidates = {c["composite_pattern_id"]: c for c in candidate_list}
        pair_list = _jsonlines(output/drawing/"joint_analysis.jsonl")
        pairs = {p["joint_record_id"]: p for p in pair_list}
        _require(len(candidates) == len(candidate_list) and candidates.keys() == patterns.keys(),
                 "A frozen candidate was lost, duplicated or invented.")
        _require(len(pairs) == len(pair_list), "Duplicate shared joint IDs.")
        for key, candidate in candidates.items():
            original = patterns[key]
            _require(hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() ==
                     candidate["baseline_pattern_sha256"], "An original candidate record changed.")
            _require(candidate["grounded_object_id"] is None and candidate["range_memberships"] ==
                     original["range_memberships"], "Grounding or scope membership changed.")
            if candidate["joint_record_id"] is None:
                _require(original["pattern_hypothesis"] != "RADIAL_ARC_LEAF" and
                         candidate["nonradial_experiment_status"] == "NOT_EVALUATED", "Lost radial evaluation.")
                continue
            pair = pairs[candidate["joint_record_id"]]
            _require(pair["canonical_geometry_ids"] == [original["roles"][role][0] for role in ("arc", "leaf")]
                     and pair["leaf_boundary_side_index"] == original["leaf_boundary_side_index"],
                     "A candidate refers to another geometry or rectangle boundary.")
            _require(pair["arc_leaf_gap_over_radius"] == original["normalized_feature_vector"]["arc_leaf_gap_over_radius"],
                     "A stored geometry distance changed.")
            if pair["experiments"]["E3"]["status"] in ("RETAINED", "MULTIPLE_ALTERNATIVES"):
                all_retained.append(candidate)
        for pair in pairs.values():
            if pair["status"] == "NUMERICALLY_UNRESOLVED":
                _require(not pair["correspondences"] and pair["plot_mapping_id"] is None and
                         all(r["status"] == "NUMERICALLY_UNRESOLVED"
                             for key, r in pair["experiments"].items() if key != "A"),
                         "An unresolved input was silently assigned a valid correspondence.")
                continue
            arc, leaf = (nodes[gid] for gid in pair["canonical_geometry_ids"])
            arcpar, leafpar = (n["bounding_geometry_native"]["parameters"] for n in (arc, leaf))
            radius, center = arcpar["radius"], np.asarray(arcpar["center"])
            points = ([leafpar["start"], leafpar["end"]] if leaf["geometry_type"] == "LINE" else
                      [leafpar["corners"][pair["leaf_boundary_side_index"]],
                       leafpar["corners"][(pair["leaf_boundary_side_index"]+1) % 4]])
            ends = [center+radius*np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])
                    for degrees in (arcpar["start_angle_degrees"],
                                    arcpar["start_angle_degrees"]+arcpar["signed_sweep_degrees"])]
            relationship = pair["source_relationship"]
            _require(relationship == source_relations[relationship["relationship_id"]], "Original source relation changed.")
            _require(len(pair["correspondences"]) == 4, "Not all joint mappings were preserved.")
            for record in pair["correspondences"]:
                pivot = np.asarray(points[record["pivot_endpoint_index"]])
                distal = np.asarray(points[record["distal_endpoint_index"]])
                _require(record["pivot_endpoint_index"] != record["distal_endpoint_index"], "Same endpoint reused.")
                pivot_distance = math.hypot(*(pivot-center))
                distal_distance = math.hypot(*(distal-ends[record["arc_endpoint_index"]]))
                max_distance_error = max(max_distance_error, abs(pivot_distance-record["pivot_distance_native"]),
                                         abs(distal_distance-record["distal_distance_native"]))
                vector, radial = distal-pivot, ends[record["arc_endpoint_index"]]-center
                cosine = float(vector@radial)/(math.hypot(*vector)*math.hypot(*radial))
                angle = math.degrees(math.acos(max(-1., min(1., cosine))))
                max_angle_error = max(max_angle_error, abs(angle-record["radial_angle_error_degrees"]))
                _require(abs(record["pivot_error"]-pivot_distance/radius) < 1e-8 and
                         abs(record["distal_error"]-distal_distance/radius) < 1e-8 and
                         abs(record["length_error"]-abs(math.hypot(*vector)/radius-1)) < 1e-8,
                         "Mixed or incorrectly normalized joint features.")
            for key, letter, tau in experiments():
                saved = pair["experiments"][key]
                tolerance = 1.25 if tau is None else tau*radius
                if letter == "A":
                    _require(saved["status"] == "RETAINED", "Frozen A changed.")
                elif letter in "BC":
                    expected = _contact(pair["absolute_contact_distances_native"],
                                        tolerance if letter == "B" else min(1.25, tolerance), pair["epsilon_native"])
                    _require(expected == saved["status"], "Incorrect segment contact result.")
                else:
                    expected, passed, boundary = _joint_expected(pair["correspondences"], tolerance, pair["epsilon_native"])
                    if letter in "EF":
                        segment = pair["experiments"]["B"+key[1:]]["status"]
                        if segment == "RELATION_INCONSISTENT":
                            expected, passed = segment, []
                        elif segment == "NUMERICALLY_UNRESOLVED" and expected != "RELATION_INCONSISTENT":
                            expected, passed = segment, []
                    _require(saved["status"] == expected and saved["valid_mapping_ids"] == passed and
                             saved["boundary_mapping_ids"] == boundary, "Incorrect coherent joint decision.")
            for i in range(len(RULE["tau_grid"])):
                _require(pair["experiments"][f"B{i}"]["status"] == pair["experiments"][f"C{i}"]["status"] and
                         pair["experiments"][f"E{i}"]["status"] == pair["experiments"][f"F{i}"]["status"],
                         "An algebraically redundant ablation spuriously changed retention.")
        rows = [r for r in range_rows if r["drawing"] == drawing]
        scope_index = {(s["anchor_observation_id"], s["radius_multiplier"]): s for s in baseline["scopes"]}
        _require(len(rows) == 54*len(experiments()), "Missing scope experiments.")
        _require(len({(r["anchor_observation_id"], r["radius_multiplier"], r["experiment"]) for r in rows}) == len(rows),
                 "Repeated scope experiments.")
        for row in rows:
            scope = scope_index[row["anchor_observation_id"], int(row["radius_multiplier"])]
            _audit_counts(row, [candidates[pid] for pid in scope["composite_pattern_ids"]], pairs)
        selected_features = [r for r in feature_rows if r["drawing"] == drawing]
        _require({r["composite_pattern_id"] for r in selected_features} ==
                 {key for key, c in candidates.items() if c["joint_record_id"] is not None},
                 "The feature cohort differs from the original radial cohort.")
        for row in selected_features:
            pair = pairs[row["joint_record_id"]]
            if pair["status"] == "NUMERICALLY_UNRESOLVED":
                _require(row["plot_mapping_id"] == "" and row["pivot_error"] == "" and row["distal_error"] == "",
                         "Missing joint features were fabricated for an unresolved input.")
                continue
            mapping = next(r for r in pair["correspondences"] if r["mapping_id"] == row["plot_mapping_id"])
            _require(mapping["mapping_id"] == min(pair["correspondences"], key=lambda r: (
                r["joint_required_tau"], r["mapping_id"]))["mapping_id"], "Wrong coherent plot representative.")
            for key in ("pivot_error", "distal_error", "length_error", "radial_angle_error_degrees"):
                _require(float(row[key]) == mapping[key], "Plot columns came from different mappings.")
        checks[drawing] = {"candidate_records": len(candidates), "unique_pairs": len(pairs),
                           "joint_correspondences": sum(len(p["correspondences"]) for p in pairs.values()),
                           "scope_experiments": len(rows), "radial_feature_rows": len(selected_features)}
        del baseline, patterns, nodes, source_relations, pair_list, pairs
    _require(max_distance_error < 1e-8 and max_angle_error < 1e-4, "Independent distance or angle audit failed.")
    review = _review_sheets(output, all_retained)
    _write(output/"numerical_audit.json", {
        "status": "ALL_PERSISTED_JOINT_STATES_REFERENCES_AND_SCOPE_DENOMINATORS_VERIFIED",
        "drawings": checks, "max_independent_distance_delta_native": max_distance_error,
        "max_acos_vs_atan2_angle_delta_degrees": max_angle_error, "retained_review": review})
    verification["auditor_sha256"] = _sha(Path(__file__))
    verification["status"] = "INDEPENDENT_NUMERICAL_AUDIT_PASSED_VISUAL_REVIEW_PENDING"
    verification["result_sha256"] = {str(p.relative_to(output)): _sha(p) for p in output.rglob("*")
                                       if p.is_file() and p.name != "verification.json"}
    (output/"verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Independent audit passed", checks, review, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"comparison_validation"/"composite_geometric_pattern_analysis_v1_1")
    audit(parser.parse_args().output.resolve())
