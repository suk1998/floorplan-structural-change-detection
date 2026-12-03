"""Sensitivity study of frozen Composite v1 records; never regenerate geometry."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from scipy.stats import rankdata

from comparison_validation.audit_composite_geometry import _transform
from comparison_validation.run_composite_geometry import ROOT, _crop, _draw_model, load
from comparison_validation.run_symbol_guided_geometry import _image, _sha, _write
from floorplan_change.composite_geometry import geometry_points, leaf_view
from floorplan_change.scale_aware_geometry import RULE, TAUS, analyze_pair, experiments, joint_correspondences
from floorplan_change.symbol_guided_geometry import _id


SOURCE = ROOT / "comparison_validation" / "composite_geometric_pattern_analysis_v1"
REPORT = ROOT / "docs" / "FSCD_COMPOSITE_GEOMETRIC_PATTERN_ANALYSIS_V1_1_2026-12-03.md"
FEATURES = (
    "radius_native", "radius_over_anchor", "absolute_tolerance_over_radius", "leaf_length_native", "length_ratio",
    "length_error", "pivot_error", "distal_error", "radial_angle_error_degrees",
    "normalized_rms", "max_radial_deviation_native", "curvature_cv", "joint_required_tau",
    "leaf_thickness_over_radius", "arc_leaf_gap_over_radius", "sweep_degrees",
    "segment_contact_error_native", "segment_contact_error_over_radius", "frame_context_min_distance_native",
)
CORRELATION_FEATURES = ("radius_over_anchor", "length_error", "pivot_error", "distal_error",
                        "radial_angle_error_degrees", "normalized_rms")
ACCEPTED = {"RETAINED", "MULTIPLE_ALTERNATIVES"}


def _csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No records to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _jsonline(file, value):
    file.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")


def _model(node):
    return {"canonical_geometry_id": node["canonical_geometry_id"], "frame_id": node["frame_id"],
            "geometry_type": node["geometry_type"],
            "native": {"parameters": node["bounding_geometry_native"]["parameters"],
                       "errors": node["native_fitting_error"]}}


def summary(candidates, pairs, key):
    states = Counter(pairs[c["joint_record_id"]]["experiments"][key]["status"]
                     if c["joint_record_id"] is not None else "NOT_EVALUATED" for c in candidates)
    retained = states["RETAINED"]+states["MULTIPLE_ALTERNATIVES"]
    evaluated = retained+states["RELATION_INCONSISTENT"]
    total = len(candidates)
    return {
        "input_candidates": total, "retained": retained, "evaluated": evaluated,
        "relation_inconsistent": states["RELATION_INCONSISTENT"],
        "numerically_unresolved": states["NUMERICALLY_UNRESOLVED"],
        "not_evaluated": states["NOT_EVALUATED"], "multiple_correspondences": states["MULTIPLE_ALTERNATIVES"],
        "partial_support": sum(c["support_status"] == "PARTIAL_SUPPORT" for c in candidates),
        "partial_support_retained": sum(
            c["support_status"] == "PARTIAL_SUPPORT" and c["joint_record_id"] is not None and
            pairs[c["joint_record_id"]]["experiments"][key]["status"] in ACCEPTED for c in candidates),
        "approximation_sensitive": sum(
            pairs[c["joint_record_id"]]["experiments"][key]["approximation_sensitive"] is True
            for c in candidates if c["joint_record_id"] is not None),
        "retention_rate_evaluated": retained/evaluated if evaluated else None,
        "reduction_rate_evaluated": 1-retained/evaluated if evaluated else None,
        "retained_over_all": retained/total if total else None,
        "not_rejected_over_all": 1-states["RELATION_INCONSISTENT"]/total if total else None,
        "data_preservation_rate": 1.,
    }


def _number(value):
    return f"{value:.3g}"


def _axes(canvas, index, title, xmin, xmax, ymin, ymax, columns=3):
    width, height = 530, 320
    ox, oy = (index % columns)*width, (index//columns)*height
    left, top, right, bottom = ox+64, oy+49, ox+width-24, oy+height-47
    cv2.putText(canvas, title, (ox+12, oy+22), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
    if xmax <= xmin:
        xmax = xmin+1
    if ymax <= ymin:
        ymax = ymin+1
    cv2.rectangle(canvas, (left, top), (right, bottom), (150, 150, 150), 1)
    for t in (0., .5, 1.):
        x, y = round(left+t*(right-left)), round(bottom-t*(bottom-top))
        cv2.putText(canvas, _number(xmin+t*(xmax-xmin)), (x-12, bottom+20),
                    cv2.FONT_HERSHEY_SIMPLEX, .34, (30, 30, 30), 1)
        cv2.putText(canvas, _number(ymin+t*(ymax-ymin)), (ox+3, y+4),
                    cv2.FONT_HERSHEY_SIMPLEX, .34, (30, 30, 30), 1)
    def project(x, y):
        return np.rint(np.c_[left+(np.asarray(x)-xmin)/(xmax-xmin)*(right-left),
                             bottom-(np.asarray(y)-ymin)/(ymax-ymin)*(bottom-top)]).astype(np.int32)
    return project


def distributions(rows, output, label):
    records = {}
    hist = np.full((math.ceil(len(FEATURES)/3)*320, 1590, 3), 255, np.uint8)
    cdf = hist.copy()
    for index, feature in enumerate(FEATURES):
        values = np.asarray([r[feature] for r in rows if r.get(feature) is not None], dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("A distribution contains invalid feature values.")
        if not len(values):
            records[feature] = {"observed": 0, "missing": len(rows), "quantiles": None}
            for image in (hist, cdf):
                _axes(image, index, feature+" NOT OBSERVED", 0, 1, 0, 1)
            continue
        quantiles = np.quantile(values, [0, .01, .05, .25, .5, .75, .95, .99, 1])
        log = bool(values.max() > 100*max(float(np.median(values)), 1e-12) or
                   feature in ("radius_native", "radius_over_anchor", "absolute_tolerance_over_radius"))
        displayed = np.log10(1+values) if log else values
        counts, bins = np.histogram(displayed, bins=40)
        records[feature] = {
            "observed": len(values), "missing": len(rows)-len(values), "zero_count": int(np.sum(values == 0)),
            "quantile_probabilities": [0, .01, .05, .25, .5, .75, .95, .99, 1],
            "quantiles": quantiles.tolist(), "median": float(quantiles[4]),
            "interquartile_range": float(quantiles[5]-quantiles[3]),
            "histogram_edges_original_units": (10**bins-1 if log else bins).tolist(),
            "histogram_counts": counts.tolist(), "display_transform": "log10(1+x)" if log else "identity",
        }
        title = feature+(" [log10(1+x)]" if log else "")
        project = _axes(hist, index, title, bins[0], bins[-1], 0, max(counts))
        for a, b, count in zip(bins[:-1], bins[1:], counts):
            points = project([a, b], [0, count])
            cv2.rectangle(hist, tuple(points[1]*[0, 1]+points[0]*[1, 0]), tuple(points[1]*[1, 0]+points[0]*[0, 1]),
                          (200, 125, 45), -1)
        ordered = np.sort(displayed)
        project = _axes(cdf, index, title, ordered[0], ordered[-1], 0, 1)
        cv2.polylines(cdf, [project(ordered, np.arange(1, len(ordered)+1)/len(ordered))],
                      False, (200, 100, 0), 1, cv2.LINE_AA)
    _image(output/f"{label}-histograms.png", hist)
    _image(output/f"{label}-ecdf-and-feature-retention.png", cdf)
    return records


def correlations(rows):
    features = CORRELATION_FEATURES
    result = {"features": list(features), "pearson": [], "spearman": [], "pair_counts": []}
    for a in features:
        pearson, spearman, counts = [], [], []
        for b in features:
            samples = [(r[a], r[b]) for r in rows if r.get(a) is not None and r.get(b) is not None]
            counts.append(len(samples))
            if len(samples) < 2:
                pearson.append(None)
                spearman.append(None)
                continue
            x, y = np.asarray(samples).T
            constant = np.ptp(x) == 0 or np.ptp(y) == 0
            pearson.append(None if constant else float(np.corrcoef(x, y)[0, 1]))
            spearman.append(None if constant else float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]))
        result["pearson"].append(pearson)
        result["spearman"].append(spearman)
        result["pair_counts"].append(counts)
    return result


def feature_plots(rows, output):
    scatter = np.full((640, 1590, 3), 255, np.uint8)
    for index, (xkey, ykey) in enumerate((
            ("radius_native", "absolute_tolerance_over_radius"), ("radius_native", "segment_contact_error_over_radius"),
            ("length_ratio", "pivot_error"), ("pivot_error", "distal_error"),
            ("length_ratio", "radial_angle_error_degrees"),
            ("segment_contact_error_native", "segment_contact_error_over_radius"))):
        samples = [(r[xkey], r[ykey]) for r in rows if r.get(xkey) is not None and r.get(ykey) is not None]
        x, y = np.log10(1+np.asarray(samples)).T
        project = _axes(scatter, index, f"{xkey} / {ykey} [log10(1+x)]", min(x), max(x), min(y), max(y))
        points = np.unique(project(x, y), axis=0)
        scatter[points[:, 1], points[:, 0]] = (190, 100, 0)
    _image(output/"feature-scatter.png", scatter)
    relation = correlations(rows)
    canvas = np.full((670, 1100, 3), 255, np.uint8)
    for panel, metric in enumerate(("pearson", "spearman")):
        for i, a in enumerate(CORRELATION_FEATURES):
            cv2.putText(canvas, str(i+1)+" "+a, (panel*550+4, 25+20*i), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
            for j, value in enumerate(relation[metric][i]):
                x, y = panel*550+45+j*75, 190+i*68
                color = (220, 220, 220) if value is None else (
                    (255, round(255*(1-value)), round(255*(1-value))) if value >= 0 else
                    (round(255*(1+value)), round(255*(1+value)), 255))
                cv2.rectangle(canvas, (x, y), (x+70, y+62), color, -1)
                cv2.putText(canvas, "NA" if value is None else f"{value:.2f}", (x+8, y+36),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
        cv2.putText(canvas, metric.upper()+"; PAIRWISE FINITE, NO INDEPENDENCE CLAIM",
                    (panel*550+8, 652), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 0, 0), 1)
    _image(output/"feature-correlations.png", canvas)
    return relation


def retention_curves(rows, output):
    canvas = np.full((960, 1590, 3), 255, np.uint8)
    for index, (drawing, cohort) in enumerate(
            (d, c) for d in ("84a-reference", "84a-target") for c in ("ALL", "C4", "C9", "C10")):
        selected = [r for r in rows if r["drawing"] == drawing and r["cohort"] == cohort and r["group"] == "ALL"]
        project = _axes(canvas, index, drawing+" "+cohort+" x=log10(tau)", -3, 0, 0, 1)
        for letter, color in (("B", (210, 80, 0)), ("E", (0, 110, 230))):
            curve = [next(r for r in selected if r["experiment"] == f"{letter}{i}") for i in range(len(TAUS))]
            valid = [r for r in curve if r["retention_rate_evaluated"] is not None]
            if valid:
                cv2.polylines(canvas, [project(np.log10([r["tau"] for r in valid]),
                                               [r["retention_rate_evaluated"] for r in valid])],
                              False, color, 2, cv2.LINE_AA)
        absolute = next(r for r in selected if r["experiment"] == "D")["retention_rate_evaluated"]
        if absolute is not None:
            cv2.polylines(canvas, [project([-3, 0], [absolute, absolute])], False, (130, 130, 130), 1)
        x, y = index % 3*530+65, index//3*320+305
        cv2.putText(canvas, "B=C blue; E=F orange; D gray; A=1; not accuracy",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, .33, (0, 0, 0), 1)
    _image(output/"candidate-retention-curves.png", canvas)


def endpoint_ablation(candidates, pairs, drawing):
    rows = []
    for cohort in ("ALL", "C4", "C9", "C10"):
        members = [c for c in candidates if c["joint_record_id"] is not None and
                   (cohort == "ALL" or c["marker"] == cohort)]
        for weighting, selected in (
                ("ATOMIC", members), ("UNIQUE_PAIR", list({c["joint_record_id"]: c for c in members}.values()))):
            for i, tau in enumerate(TAUS):
                counts = Counter()
                for candidate in selected:
                    pair = pairs[candidate["joint_record_id"]]
                    records = pair["correspondences"]
                    if not records:
                        counts["numerically_unresolved"] += 1
                        continue
                    pivot = min(r["pivot_error"] for r in records)
                    distal = min(r["distal_error"] for r in records)
                    joint = min(r["joint_required_tau"] for r in records)
                    counts["pivot_only"] += pivot <= tau
                    counts["distal_only"] += distal <= tau
                    counts["invalid_independent_conjunction"] += max(pivot, distal) <= tau
                    counts["actual_joint_conjunction"] += joint <= tau
                    counts["illusory_independent_matches"] += max(pivot, distal) <= tau < joint
                    counts["joint_boundary_within_numerical_epsilon"] += (
                        abs(joint-tau) <= pair["epsilon_native"]/pair["radius_native"])
                rows.append({"drawing": drawing, "cohort": cohort, "weighting": weighting, "tau": tau,
                             "input_radial": len(selected), **{key: counts[key] for key in (
                                 "pivot_only", "distal_only", "invalid_independent_conjunction",
                                 "actual_joint_conjunction", "illusory_independent_matches",
                                 "joint_boundary_within_numerical_epsilon", "numerically_unresolved")}})
    return rows


def _draw_hypotheses(canvas, patterns, models, origin):
    arcs, leaves = set(), set()
    for pattern in patterns:
        if pattern["pattern_hypothesis"] == "RADIAL_ARC_LEAF":
            arcs.add(pattern["roles"]["arc"][0])
            leaves.add((pattern["roles"]["leaf"][0], pattern["leaf_boundary_side_index"]))
    for gid in sorted(arcs):
        _draw_model(canvas, models[gid], origin)
    for gid, side in sorted(leaves, key=str):
        _draw_model(canvas, leaf_view(models[gid], side), origin)


def drawing_overview(image, anchor, patterns, candidates, pairs, models):
    center = np.asarray(anchor["geometry"]["native"]["center"])
    radius = anchor["geometry"]["native"]["radius"]
    original, origin = _crop(image, [*(center-9*radius), *(center+9*radius)], padding=0)
    selected = [p for p in patterns if 8 in p["range_memberships"]]
    by_id = {c["composite_pattern_id"]: c for c in candidates}
    panels = []
    titles = ["ORIGINAL", "A: FROZEN SEGMENT CONTACT", "B: RELATIVE SEGMENT", "D: JOINT ABSOLUTE",
              "E: JOINT RELATIVE", "E: UNRESOLVED OR PARTIAL SUPPORT", "E: RELATION INCONSISTENT",
              "OTHER MOTIFS UNCHANGED / NOT EVALUATED"]
    for index in range(8):
        chosen = []
        for p in selected:
            c = by_id[p["composite_pattern_id"]]
            pair = pairs.get(c["joint_record_id"])
            state = pair["experiments"]["E3"]["status"] if pair else "NOT_EVALUATED"
            if (index == 1 and pair or index in (2, 3, 4) and pair and
                    pair["experiments"][("B3", "D", "E3")[index-2]]["status"] in ACCEPTED or
                    index == 5 and pair and (state == "NUMERICALLY_UNRESOLVED" or
                                             c["support_status"] == "PARTIAL_SUPPORT") or
                    index == 6 and state == "RELATION_INCONSISTENT" or index == 7 and not pair):
                chosen.append(p)
        canvas = original.copy()
        _draw_hypotheses(canvas, chosen, models, origin)
        if index == 7:
            for gid in sorted({gid for p in chosen for gid in p["constituent_canonical_geometry_ids"]}):
                _draw_model(canvas, models[gid], origin)
        cv2.circle(canvas, tuple(np.rint(center-origin).astype(int)), round(radius), (0, 160, 0), 1)
        panel = np.full((565, 520, 3), 255, np.uint8)
        panel[45:] = cv2.resize(canvas, (520, 520), interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel, titles[index], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
        cv2.putText(panel, f"references {len(chosen)}; NOT OBJECTS", (6, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, .37, (0, 0, 0), 1)
        panels.append(panel)
    return np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:])])


def joint_image(image, pattern, pair, models):
    canvas, origin = _crop(image, pattern["native"]["bbox"], padding=12)
    arc = models[pattern["roles"]["arc"][0]]
    leaf = leaf_view(models[pattern["roles"]["leaf"][0]], pattern["leaf_boundary_side_index"])
    points, ends = geometry_points(leaf), geometry_points(arc)
    center = np.asarray(arc["native"]["parameters"]["center"])
    panels = []
    entries = [None, None, *pair["correspondences"]]
    scale = min(420/canvas.shape[1], 370/canvas.shape[0])
    size = tuple(np.rint(np.asarray(canvas.shape[1::-1])*scale).astype(int))
    for index, record in enumerate(entries):
        current = cv2.resize(canvas, size, interpolation=cv2.INTER_NEAREST)
        if index:
            _draw_model(current, arc, origin, scale)
            _draw_model(current, leaf, origin, scale)
        texts = ["ORIGINAL PDF" if index == 0 else "A BASELINE; ALL DATA PRESERVED"]
        if record:
            q = np.rint((np.vstack([points[record["pivot_endpoint_index"]], center,
                                    points[record["distal_endpoint_index"]], ends[record["arc_endpoint_index"]]])-origin)*scale).astype(int)
            for a, b in ((q[0], q[1]), (q[2], q[3])):
                cv2.line(current, tuple(a), tuple(b), (160, 0, 160), 1, cv2.LINE_AA)
                cv2.circle(current, tuple(a), 2, (0, 0, 220), 1)
            experiment = pair["experiments"]["E3"]
            mapping_state = ("PASS" if record["mapping_id"] in experiment["valid_mapping_ids"] else
                             "UNRESOLVED" if record["mapping_id"] in experiment["boundary_mapping_ids"] else "FAIL")
            texts = [record["mapping_id"]+" JOINT, NOT INDEPENDENT MINIMA",
                     f"pivot={record['pivot_error']:.5g} distal={record['distal_error']:.5g}",
                     f"L/r={record['length_ratio']:.5g} angle={record['radial_angle_error_degrees']:.5g}deg",
                     "THIS MAPPING E(display tau): "+mapping_state,
                     "CANDIDATE: "+experiment["status"]]
        panel = np.full((460, 420, 3), 255, np.uint8)
        for i, text in enumerate(texts):
            cv2.putText(panel, text, (6, 17+i*17), cv2.FONT_HERSHEY_SIMPLEX, .37, (0, 0, 0), 1)
        x = (420-size[0])//2
        panel[90:90+size[1], x:x+size[0]] = current
        panels.append(panel)
    return np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])


def scope_heatmap(rows):
    canvas = np.full((380, 1260, 3), 255, np.uint8)
    for panel, letter in enumerate(("B", "E", "F")):
        ox = panel*420
        cv2.putText(canvas, letter+" RETAINED / EVALUATED (not accuracy)", (ox+4, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
        for i, tau in enumerate(TAUS):
            cv2.putText(canvas, f"tau {_number(tau)}", (ox+4, 73+i*40),
                        cv2.FONT_HERSHEY_SIMPLEX, .37, (0, 0, 0), 1)
            for j, multiplier in enumerate((2, 4, 8)):
                row = next(r for r in rows if r["experiment"] == f"{letter}{i}" and r["radius_multiplier"] == multiplier)
                rate = row["retention_rate_evaluated"]
                color = (220, 220, 220) if rate is None else (230, round(255*(1-rate)), round(255*(1-rate)))
                x, y = ox+100+j*100, 48+i*40
                cv2.rectangle(canvas, (x, y), (x+94, y+35), color, -1)
                cv2.putText(canvas, "NA" if rate is None else f"{rate:.3f}", (x+10, y+23),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
        for j, multiplier in enumerate((2, 4, 8)):
            cv2.putText(canvas, f"{multiplier}r", (ox+130+j*100, 365),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
    return canvas


def actual_transform_audit(arc, leaf, side):
    baseline = joint_correspondences(arc, leaf, side)
    records = []
    for degrees, scale, reflected, shift in (
            (0, 1, False, [1e7, -2e7]), (37, 1, False, [0, 0]),
            (0, 3, False, [0, 0]), (0, 1, True, [0, 0]), (123, .25, True, [1e5, -2e5])):
        a = math.radians(degrees)
        matrix = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        if reflected:
            matrix = matrix@np.diag([-1, 1])
        current = joint_correspondences(*[_transform(g, matrix, scale, np.asarray(shift)) for g in (arc, leaf)], side)
        maximum = 0.
        for old, new in zip(baseline["correspondences"], current["correspondences"]):
            for feature in ("pivot_error", "distal_error", "length_error", "radial_angle_error_degrees"):
                maximum = max(maximum, abs(old[feature]-new[feature]))
            maximum = max(maximum, abs(new["signed_radial_sine"]-old["signed_radial_sine"]*(-1 if reflected else 1)))
        if maximum > 1e-5 or current["plot_mapping_id"] != baseline["plot_mapping_id"]:
            raise ValueError("A real-model transform changed relative joint correspondence features.")
        relative = lambda value, tau: [r["mapping_id"] for r in value["correspondences"]
                                      if r["joint_required_tau"] < tau-value["epsilon_native"]/value["radius_native"]]
        invariant = all(relative(baseline, tau) == relative(current, tau) for tau in TAUS)
        if not invariant:
            raise ValueError("A real-model transform changed a non-boundary relative endpoint decision.")
        records.append({"rotation": degrees, "scale": scale, "reflection": reflected, "translation": shift,
                        "max_relative_feature_error": maximum,
                        "mapping_preserved": current["plot_mapping_id"] == baseline["plot_mapping_id"],
                        "relative_endpoint_decisions_preserved": invariant,
                        "absolute_endpoint_mappings_before": [
                            r["mapping_id"] for r in baseline["correspondences"]
                            if max(r["pivot_distance_native"], r["distal_distance_native"]) < 1.25-baseline["epsilon_native"]],
                        "absolute_endpoint_mappings_after": [
                            r["mapping_id"] for r in current["correspondences"]
                            if max(r["pivot_distance_native"], r["distal_distance_native"]) < 1.25-current["epsilon_native"]]})
    return records


def _feature_row(candidate, pair, anchor_radius, original_feature):
    record = next((r for r in pair["correspondences"] if r["mapping_id"] == pair["plot_mapping_id"]), {})
    errors = pair["arc_fitting_errors_native"]
    radius = pair.get("radius_native")
    return {
        "drawing": candidate["drawing"], "visual_alias": candidate["visual_alias"],
        "composite_pattern_id": candidate["composite_pattern_id"], "joint_record_id": candidate["joint_record_id"],
        "plot_mapping_id": pair["plot_mapping_id"], "radius_native": radius,
        "radius_over_anchor": radius/anchor_radius if radius is not None else None,
        "absolute_tolerance_over_radius": pair["relative_baseline_tolerance"],
        "leaf_length_native": pair.get("leaf_length_native"),
        **{key: record.get(key) for key in ("length_ratio", "length_error", "pivot_error", "distal_error",
                                           "radial_angle_error_degrees", "joint_required_tau")},
        "normalized_rms": errors.get("normalized_rms"), "max_radial_deviation_native": errors.get("max_radial_deviation"),
        "curvature_cv": errors.get("curvature_cv"), "leaf_thickness_over_radius": pair["leaf_thickness_over_radius"],
        "arc_leaf_gap_over_radius": pair["arc_leaf_gap_over_radius"],
        "segment_contact_error_native": max(pair["absolute_contact_distances_native"]),
        "segment_contact_error_over_radius": max(pair["absolute_contact_distances_native"])/radius if radius else None,
        "frame_context_count": len(original_feature["pivot_frame_context"]),
        "frame_context_min_distance_native": min(
            (x["pivot_to_frame_over_arc_radius"]*radius for x in original_feature["pivot_frame_context"]),
            default=None) if radius is not None else None,
        "shared_source_primitive_count": len(pair["source_relationship"]["shared_source_primitive_ids"]),
        "shared_source_edge_count": len(pair["source_relationship"]["shared_source_edge_ids"]),
        "curvature_sign_consistent": pair["arc_parameters_native"].get("curvature_sign_consistent"),
        "direction_consistent": pair["arc_parameters_native"].get("direction_consistent"),
        "sweep_degrees": abs(pair["arc_parameters_native"]["signed_sweep_degrees"]),
        "leaf_geometry_type": pair["leaf_geometry_type"], "support_status": candidate["support_status"],
        "center_projects_strictly_inside_leaf": pair.get("center_projects_strictly_inside_leaf"),
        "length_mismatch_exceeds_two_absolute_tolerances": (
            abs(pair["leaf_length_native"]-radius) > 2*RULE["absolute_tolerance_native_px"]
            if radius is not None else None),
        "independent_minimum_required_tau_invalid_correspondence":
            pair.get("independent_minimum_required_tau_invalid_correspondence"),
    }


def run(output):
    if output.exists():
        raise FileExistsError(f"Existing output is never overwritten: {output}")
    prior = load(SOURCE/"verification.json")
    protected = {Path(p): digest for p, digest in prior["protected_sha256"].items()}
    protected.update({SOURCE/p: digest for p, digest in prior["result_sha256"].items()})
    protected[SOURCE/"verification.json"] = _sha(SOURCE/"verification.json")
    protected.update({ROOT/p: digest for p, digest in prior["implementation_sha256"].items()})
    protected[ROOT/"comparison_validation"/"audit_composite_geometry.py"] = prior["auditor_sha256"]
    old_report = REPORT.with_name("FSCD_COMPOSITE_GEOMETRIC_PATTERN_ANALYSIS_V1_2026-12-03.md")
    protected[old_report] = _sha(old_report)
    for p, digest in protected.items():
        if _sha(p) != digest:
            raise ValueError(f"Frozen input changed before study: {p}")
    implementation = {str(p.relative_to(ROOT)): _sha(p) for p in (
        Path(__file__), ROOT/"floorplan_change"/"scale_aware_geometry.py", ROOT/"tests"/"test_scale_aware_geometry.py")}
    output.mkdir(parents=True)
    _write(output/"rule.json", RULE)
    _write(output/"run_start.json", {
        "protected_sha256": {str(p): h for p, h in protected.items()}, "implementation_sha256": implementation,
        "preregistered_design": REPORT.read_text(encoding="utf-8"), "preregistered_design_sha256": _sha(REPORT)})
    pdfs = {_sha(p): p for p in (ROOT/"source_drawings").glob("*.pdf")}
    all_features, all_summaries, all_ranges, all_endpoint_ablations, focused, drawing_counts = [], [], [], [], {}, {}
    max_joint_delta = 0.
    for drawing in ("84a-reference", "84a-target"):
        print("Loading frozen", drawing, flush=True)
        data = load(SOURCE/drawing/"composite_geometry.json")
        if data["version"] != RULE["input_version"]:
            raise ValueError("The study requires unmodified Composite v1.")
        models = {n["canonical_geometry_id"]: _model(n) for n in data["nodes"]}
        relationships = {tuple(r["canonical_geometry_ids"]): r for r in data["relationships"]}
        anchors = {a["anchor"]["observation_id"]: a["anchor"] for a in data["anchors"]}
        patterns = {p["composite_pattern_id"]: p for p in data["composite_patterns"]}
        destination = output/drawing
        destination.mkdir()
        pairs, candidates = {}, []
        scale = data["frame"]["render_scale"]
        by_anchor = {aid: [] for aid in anchors}
        with (destination/"candidate_results.jsonl").open("x", encoding="utf-8") as file:
            for p in patterns.values():
                aid = p["anchor_observation_id"]
                anchor = anchors[aid]
                pair_id = None
                if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF":
                    gids = [p["roles"][role][0] for role in ("arc", "leaf")]
                    side = p["leaf_boundary_side_index"]
                    pair_id = _id(data["frame"]["frame_id"]+":joint:", [*gids, side])
                    if pair_id not in pairs:
                        arc, leaf = (models[gid] for gid in gids)
                        pair = analyze_pair(arc, leaf, p["normalized_feature_vector"], side, scale)
                        pair.update({"joint_record_id": pair_id, "canonical_geometry_ids": gids,
                                     "source_relationship": relationships[tuple(sorted(gids))]})
                        for record in pair["correspondences"]:
                            pp = geometry_points(leaf_view(leaf, side))
                            ends = geometry_points(arc)
                            center = arc["native"]["parameters"]["center"]
                            pivot = pp[record["pivot_endpoint_index"]]
                            distal = pp[record["distal_endpoint_index"]]
                            arce = ends[record["arc_endpoint_index"]]
                            for actual, expected in (
                                    (math.hypot(*(pivot-center)), record["pivot_distance_native"]),
                                    (math.hypot(*(distal-arce)), record["distal_distance_native"])):
                                max_joint_delta = max(max_joint_delta, abs(actual-expected))
                            if record["pivot_endpoint_index"] == record["distal_endpoint_index"]:
                                raise ValueError("One endpoint was reused in a joint correspondence.")
                        pairs[pair_id] = pair
                candidate = {
                    "drawing": drawing, "composite_pattern_id": p["composite_pattern_id"],
                    "visual_alias": p["visual_alias"], "anchor_observation_id": aid,
                    "marker": anchor["visualization_marker"], "pattern_hypothesis": p["pattern_hypothesis"],
                    "range_memberships": p["range_memberships"], "joint_record_id": pair_id,
                    "support_status": "PARTIAL_SUPPORT" if p["support_status"] == "PARTIAL" else p["support_status"],
                    "baseline_pattern_pointer": str(SOURCE/drawing/"composite_geometry.json"),
                    "baseline_pattern_sha256": hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest(),
                    "nonradial_experiment_status": "NOT_EVALUATED" if pair_id is None else None,
                    "grounded_object_id": None,
                }
                candidates.append(candidate)
                by_anchor[aid].append(candidate)
                _jsonline(file, candidate)
                if pair_id is not None:
                    all_features.append(_feature_row(candidate, pairs[pair_id], anchor["geometry"]["native"]["radius"],
                                                     p["normalized_feature_vector"]))
        with (destination/"joint_analysis.jsonl").open("x", encoding="utf-8") as file:
            for pair in pairs.values():
                _jsonline(file, pair)
        print(drawing, "saved", len(candidates), "input references;", len(pairs), "unique joint records", flush=True)
        per_drawing = [r for r in all_features if r["drawing"] == drawing]
        all_endpoint_ablations.extend(endpoint_ablation(candidates, pairs, drawing))
        _write(destination/"feature_statistics.json", distributions(per_drawing, destination, "atomic"))
        _write(destination/"feature_correlations.json", correlations(per_drawing))
        family_data = load(SOURCE/drawing/"factorized_patterns.json")
        by_id = {c["composite_pattern_id"]: c for c in candidates}
        family_rows = []
        for family in family_data["families"]:
            members = [by_id[pid] for pid in family["alternative_pattern_ids"]]
            for key, letter, tau in experiments():
                metrics = summary(members, pairs, key)
                unique_valid = {c["joint_record_id"] for c in members if c["joint_record_id"] is not None and
                                pairs[c["joint_record_id"]]["experiments"][key]["status"] in ACCEPTED}
                family_rows.append({"family_id": family["factorized_family_id"], "experiment": key,
                                    "tau": tau, "unique_retained_arc_leaf_boundary_relations": len(unique_valid), **metrics})
        _csv(destination/"family_retention.csv", family_rows)
        cohort_feature_statistics = {}
        feature_by_id = {r["composite_pattern_id"]: r for r in per_drawing}
        for cohort_name in ("ALL", "C4", "C9", "C10"):
            cohort = candidates if cohort_name == "ALL" else [c for c in candidates if c["marker"] == cohort_name]
            groups = {"ALL": cohort}
            radial = [c for c in cohort if c["joint_record_id"] is not None]
            groups.update({
                "RADIUS_BELOW_ABSOLUTE_TOLERANCE": [c for c in radial if pairs[c["joint_record_id"]].get("radius_native", math.inf) < 1.25],
                "CENTER_INTERIOR_PROJECTION": [c for c in radial if pairs[c["joint_record_id"]].get("center_projects_strictly_inside_leaf")],
                "LENGTH_IMPOSSIBLE_FOR_TWO_ABSOLUTE_ENDPOINT_CONTACTS": [
                    c for c in radial if feature_by_id[c["composite_pattern_id"]]["length_mismatch_exceeds_two_absolute_tolerances"]],
                "PARTIAL_SUPPORT": [c for c in radial if c["support_status"] == "PARTIAL_SUPPORT"],
            })
            cohort_feature_statistics[cohort_name] = {}
            for group_name, members in groups.items():
                values = [feature_by_id[c["composite_pattern_id"]] for c in members if c["joint_record_id"] is not None]
                statistics = {}
                for feature in FEATURES:
                    observed = [r[feature] for r in values if r[feature] is not None]
                    statistics[feature] = {
                        "observed": len(observed), "missing": len(values)-len(observed),
                        "quantile_probabilities": [0, .05, .25, .5, .75, .95, 1],
                        "quantiles": np.quantile(observed, [0, .05, .25, .5, .75, .95, 1]).tolist() if observed else None,
                    }
                cohort_feature_statistics[cohort_name][group_name] = statistics
                for key, letter, tau in experiments():
                    all_summaries.append({"drawing": drawing, "cohort": cohort_name, "group": group_name,
                                          "experiment": key, "condition": letter, "tau": tau,
                                          **summary(members, pairs, key)})
            if cohort_name != "ALL":
                distributions([feature_by_id[c["composite_pattern_id"]] for c in radial], destination, cohort_name)
        _write(destination/"cohort_feature_statistics.json", cohort_feature_statistics)
        range_rows = []
        for scope in data["scopes"]:
            members = [by_id[pid] for pid in scope["composite_pattern_ids"]]
            for key, letter, tau in experiments():
                range_rows.append({"drawing": drawing, "marker": scope["marker"],
                                   "anchor_observation_id": scope["anchor_observation_id"],
                                   "radius_multiplier": scope["radius_multiplier"], "experiment": key,
                                   "condition": letter, "tau": tau, **summary(members, pairs, key)})
        all_ranges.extend(range_rows)
        with pymupdf.open(pdfs[data["frame"]["source_sha256"]]) as document:
            pixmap = document[data["frame"]["page_index"]].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            image = cv2.cvtColor(np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n),
                                 cv2.COLOR_RGB2GRAY)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for aid, anchor in anchors.items():
            marker = anchor["visualization_marker"]
            rows = [r for r in range_rows if r["anchor_observation_id"] == aid]
            _image(destination/f"{marker}-scope-summary.png", scope_heatmap(rows))
            _image(destination/f"{marker}-8r.png", drawing_overview(
                image, anchor, [patterns[c["composite_pattern_id"]] for c in by_anchor[aid]],
                by_anchor[aid], pairs, models))
        focused[drawing] = {}
        for marker in ("C4", "C9", "C10"):
            options = [c for c in candidates if c["marker"] == marker and c["joint_record_id"] is not None]
            valid = [c for c in options if pairs[c["joint_record_id"]]["status"] == "EVALUATED"]
            def best_key(c):
                pair = pairs[c["joint_record_id"]]
                return min(r["joint_required_tau"] for r in pair["correspondences"])
            selected = {
                "lowest_joint_error": min(valid, key=best_key),
                "largest_radius": max(valid, key=lambda c: pairs[c["joint_record_id"]]["radius_native"]),
                "smallest_radius": min(valid, key=lambda c: (pairs[c["joint_record_id"]]["radius_native"], best_key(c))),
                "largest_independent_minimum_optimism": max(valid, key=lambda c: best_key(c)-pairs[
                    c["joint_record_id"]]["independent_minimum_required_tau_invalid_correspondence"]),
            }
            if drawing == "84a-target" and marker == "C4":
                old = load(SOURCE/drawing/"focused_diagnostics.json")["c4_polyline_arc"]["c4_pattern_observations"]
                for p in old:
                    selected["prior_C4_"+p["visual_alias"]] = by_id[p["composite_pattern_id"]]
            for reason, candidate in selected.items():
                pair = pairs[candidate["joint_record_id"]]
                pattern = patterns[candidate["composite_pattern_id"]]
                filename = f"{marker}-{reason}-{candidate['visual_alias']}-joint.png"
                _image(destination/filename, joint_image(image, pattern, pair, models))
                focused[drawing][reason+"_"+marker] = {"candidate": candidate, "joint_record": pair,
                                                        "individual_image": filename, "selection_for_review_only": True}
                if reason.startswith("prior_C4"):
                    gids = pair["canonical_geometry_ids"]
                    focused[drawing][reason+"_"+marker]["transform_audit"] = actual_transform_audit(
                        models[gids[0]], models[gids[1]], pair["leaf_boundary_side_index"])
        drawing_counts[drawing] = {"nodes": len(data["nodes"]), "relationships": len(data["relationships"]),
                                   "candidates": len(candidates), "radial": len(per_drawing),
                                   "anchors": len(anchors), "scopes": len(data["scopes"]), "unique_pairs": len(pairs)}
        del data, models, relationships, patterns, pairs
    if sum(d["candidates"] for d in drawing_counts.values()) != 61576 or len(all_features) != 57691:
        raise ValueError("Unexpected frozen cohort size.")
    if sum(d["anchors"] for d in drawing_counts.values()) != 36 or len(all_ranges) != 108*len(experiments()):
        raise ValueError("An Anchor or scope was lost.")
    _csv(output/"features.csv", all_features)
    _csv(output/"experiment_summary.csv", all_summaries)
    _csv(output/"range_summary.csv", all_ranges)
    _csv(output/"endpoint_ablation.csv", all_endpoint_ablations)
    retention_curves(all_summaries, output)
    atomic_distribution = distributions(all_features, output, "all-atomic")
    unique = [dict(r, radius_over_anchor=None, frame_context_min_distance_native=None)
              for r in {r["joint_record_id"]: r for r in all_features}.values()]
    unique_distribution = distributions(unique, output, "unique-pair")
    correlation = feature_plots(all_features, output)
    _write(output/"feature_statistics.json", {
        "atomic": atomic_distribution, "unique_pair": unique_distribution,
        "unique_pair_anchor_normalization": "NOT_DEFINED_WITHOUT_AN_ANCHOR_EXCLUDED_NOT_ARBITRARILY_CHOSEN",
        "unique_pair_frame_context": "CONTEXT_DEPENDENT_EXCLUDED_NOT_ARBITRARILY_CHOSEN",
        "correlation_atomic": correlation, "correlation_unique_pair": correlations(unique)})
    _write(output/"focused_diagnostics.json", focused)
    if max_joint_delta > 1e-8:
        raise ValueError("Independent endpoint distance audit failed.")
    _write(output/"summary.json", {"drawings": drawing_counts, "independent_distance_max_delta_native": max_joint_delta,
                                   "operating_threshold": None, "grounded_object_id": None})
    print("Verifying all frozen input hashes after study", flush=True)
    for p, digest in protected.items():
        if _sha(p) != digest:
            raise ValueError(f"Frozen input changed during study: {p}")
    _write(output/"verification.json", {
        "status": "NUMERICAL_STUDY_PASSED_VISUAL_REVIEW_PENDING",
        "protected_file_count": len(protected), "protected_sha256": {str(p): h for p, h in protected.items()},
        "implementation_sha256": implementation,
        "result_sha256": {str(p.relative_to(output)): _sha(p) for p in output.rglob("*") if p.is_file()},
        "all_original_patterns_preserved_by_immutable_reference": 61576})
    print("Completed", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"comparison_validation"/"composite_geometric_pattern_analysis_v1_1")
    run(parser.parse_args().output.resolve())
