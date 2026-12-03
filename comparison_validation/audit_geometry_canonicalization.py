"""Independently verify saved canonical hypotheses, source support and coordinates."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from comparison_validation.run_symbol_guided_geometry import _sha, _write
from comparison_validation.run_geometry_canonicalization import SOURCE
from floorplan_change.geometry_canonicalization import fit_circular_arc, fit_line, fit_rectangle


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _distances(points, a, b):
    d = b-a
    t = np.clip((points-a)@d/np.dot(d, d), 0, 1)
    return np.linalg.norm(points-a-t[:, None]*d, axis=1)


def _radial_audit(geometry, primitives):
    n = geometry["native"]["parameters"]
    center, radius = np.asarray(n["center"]), n["radius"]
    nodes, weights = np.polynomial.legendre.leggauss(50 if not geometry["source_edge_ids"] else 16)
    t = (nodes+1)/2
    if geometry["source_edge_ids"]:
        points = np.asarray(geometry["source_points_native"])
        delta = np.diff(points, axis=0)
        samples = (points[:-1, None]+t[None, :, None]*delta[:, None]).reshape(-1, 2)
        weights = (np.linalg.norm(delta, axis=1)[:, None]*weights[None]).ravel()
    else:
        a, b, c, d = np.asarray(primitives[geometry["source_primitive_ids"][0]]["control_native"])
        u = t[:, None]
        samples = (1-u)**3*a+3*(1-u)**2*u*b+3*(1-u)*u*u*c+u**3*d
        derivative = 3*((1-u)**2*(b-a)+2*(1-u)*u*(c-b)+u*u*(d-c))
        weights = weights*np.linalg.norm(derivative, axis=1)
    weights /= weights.sum()
    distances = np.linalg.norm(samples-center, axis=1)
    rms = float(np.sqrt(np.sum(weights*(distances-radius)**2)))
    assert math.isclose(rms, geometry["native"]["errors"]["radial_rms"],
                        rel_tol=1e-6, abs_tol=1e-8*max(1., radius)), geometry["canonical_geometry_id"]
    return abs(rms-geometry["native"]["errors"]["radial_rms"])


def _radial_maximum(geometry, primitives, edges):
    p = geometry["native"]["parameters"]
    center, radius = np.asarray(p["center"]), p["radius"]
    if geometry["source_edge_ids"]:
        support = np.array([edges[key]["points"] for key in geometry["source_edge_ids"]])
        a, b = support[:, 0], support[:, 1]
        delta = b-a
        t = np.clip(np.sum((center-a)*delta, axis=1)/np.sum(delta*delta, axis=1), 0, 1)
        samples = np.vstack([a, b, a+t[:, None]*delta])
        return float(np.abs(np.linalg.norm(samples-center, axis=1)-radius).max())
    a, b, c, d = np.asarray(primitives[geometry["source_primitive_ids"][0]]["control_native"])
    coefficients = np.array([a-center, 3*(b-a), 3*(c-2*b+a), d-3*c+3*b-a])
    polynomial = np.zeros(6)
    for k in (0, 1):
        term = np.polynomial.polynomial.polymul(coefficients[:, k], coefficients[1:, k]*[1, 2, 3])
        polynomial[:len(term)] += term
    roots = np.roots(np.trim_zeros(polynomial[::-1], "f"))
    times = [0., 1., *[float(z.real) for z in roots if abs(z.imag) < 1e-6 and 0 <= z.real <= 1]]
    return max(abs(float(np.linalg.norm(np.array([1, t, t*t, t*t*t])@coefficients))-radius) for t in times)


def similarity_checks():
    angles = np.linspace(0, math.pi/2, 14)
    arc = 40*np.c_[np.cos(angles), np.sin(angles)]
    line = np.array([[0., 0.], [10., 0.], [40., 0.]])
    rectangle = np.array([[0., 0.], [40., 0.], [40., 20.], [0., 20.], [0., 0.]])
    base = fit_circular_arc(arc)
    records = []
    for angle, factor, shift in ((0, 1, [1e7, -2e7]), (37, 1, [0, 0]),
                                  (123, 3, [150, -300]), (271, .25, [-50, 80])):
        theta = math.radians(angle)
        rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        transform = lambda p: p@rotation.T*factor+shift
        fitted = fit_circular_arc(transform(arc))
        line_fit = fit_line(transform(line))
        rect_fit = fit_rectangle(transform(rectangle))
        assert all(f["status"] == "ACCEPTED_HYPOTHESIS" for f in (fitted, line_fit, rect_fit))
        center_error = float(np.linalg.norm(np.asarray(fitted["parameters"]["center"])-
                                            transform(np.asarray(base["parameters"]["center"]))))
        radius_error = abs(fitted["parameters"]["radius"]/factor-base["parameters"]["radius"])
        assert center_error < 1e-5 and radius_error < 1e-5
        assert abs(fitted["errors"]["normalized_rms"]-base["errors"]["normalized_rms"]) < 1e-8
        assert math.isclose(line_fit["parameters"]["length"]/factor, 40, abs_tol=1e-7)
        assert math.isclose(rect_fit["parameters"]["width"]/factor, 40, abs_tol=1e-7)
        assert math.isclose(rect_fit["parameters"]["height"]/factor, 20, abs_tol=1e-7)
        records.append({"rotation_degrees": angle, "uniform_scale": factor, "translation": shift,
                        "center_covariance_error": center_error, "radius_covariance_error": radius_error,
                        "normalized_rms_difference": abs(fitted["errors"]["normalized_rms"]-base["errors"]["normalized_rms"])})
    return records


def audit(output: Path) -> None:
    verification = _load(output / "verification.json")
    for section in ("protected_sha256", "implementation_sha256"):
        for path, digest in verification[section].items():
            assert _sha(Path(path)) == digest, path
    for path, digest in verification["result_sha256"].items():
        assert _sha(output / path) == digest, path
    summary = {"status": "MATHEMATICAL_AUDIT_PASSED_NOT_OBJECT_GROUND_TRUTH",
               "auditor_sha256": _sha(Path(__file__)),
               "protected_files_unchanged": len(verification["protected_sha256"]),
               "similarity_checks": similarity_checks(), "drawings": {}}
    expected_rows = {}
    for name in ("84a-reference", "84a-target"):
        source = _load(SOURCE / name / "geometry_parsing.json")
        result = _load(output / name / "canonical_geometry.json")
        assert result["frame"] == source["frame"]
        assert result["input_provenance"]["sha256"] == _sha(SOURCE / name / "geometry_parsing.json")
        primitives = source["vectors"]["primitives"]
        scale = result["frame"]["render_scale"]
        matrix = np.asarray(result["frame"]["pdf_metadata"]["native_to_page"]["matrix"])

        def transformed(points):
            p = np.asarray(points)
            q = np.c_[p, np.ones(len(p))]@matrix.T
            return q[:, :2]/q[:, 2:]

        edges = {e["id"]: e for e in result["topology"]["source_edges"]}
        for edge in edges.values():
            original = primitives[edge["primitive_id"]]
            i = int(edge["id"].rsplit(":", 1)[1])
            assert edge["points"] == original["segments_native"][i]
            assert edge["original_segment_id"] == original["existing_segment_ids"][i]
        for contact in result["topology"]["straight_edge_contacts"]:
            point = np.asarray(contact["point_native"])
            for key in contact["edge_ids"]:
                a, b = np.asarray(edges[key]["points"])
                if np.linalg.norm(b-a) > 0:
                    assert _distances(point[None], a, b)[0] < 1e-6
        models = result["geometries"]
        by_id = {g["canonical_geometry_id"]: g for g in models}
        assert len(by_id) == len(models)
        signature = lambda g: (g["geometry_type"], tuple(sorted(g["source_primitive_ids"])),
                               tuple(sorted(g["source_edge_ids"])))
        prior = _load(SOURCE.parent / "geometry_canonicalization_v1" / name / "canonical_geometry.json")
        previous = {signature(g): g["native"]["parameters"] for g in prior["geometries"]}
        del prior
        current = {signature(g): g for g in models}
        retained, removed, added = previous.keys() & current.keys(), previous.keys()-current.keys(), current.keys()-previous.keys()
        for key in retained:
            if key[0] == "LINE":
                for field in ("start", "end", "length"):
                    np.testing.assert_allclose(previous[key][field], current[key]["native"]["parameters"][field], atol=1e-10, rtol=0)
        index = {key: [] for key in primitives}
        rms_differences = []
        for geometry in models:
            assert geometry["frame_id"] == result["frame"]["frame_id"]
            assert geometry["grounded_object_id"] is None
            pids = geometry["source_primitive_ids"]
            assert geometry["source_path_ids"] == sorted({primitives[key]["path_id"] for key in pids})
            assert geometry["original_segment_ids"] == sorted({s for key in pids for s in primitives[key]["existing_segment_ids"]})
            for key in pids:
                index[key].append(geometry["canonical_geometry_id"])
            n, pdf = geometry["native"]["parameters"], geometry["pdf_page"]["parameters"]
            errors = geometry["native"]["errors"]
            for key in ("center", "start", "end"):
                if key in n:
                    np.testing.assert_allclose(transformed([n[key]])[0], pdf[key], atol=1e-8, rtol=0)
            for key in ("length", "width", "height", "radius"):
                if key in n:
                    assert math.isclose(pdf[key]*scale, n[key], abs_tol=1e-8)
            if geometry["geometry_type"] == "LINE":
                support = np.array([edges[key]["points"] for key in geometry["source_edge_ids"]]).reshape(-1, 2)
                maximum = float(_distances(support, np.asarray(n["start"]), np.asarray(n["end"])).max())
                assert maximum <= result["rule"]["line_max_error_pdf_pt"]*scale+1e-8
                assert math.isclose(maximum, errors["max_original_support_deviation"], abs_tol=1e-8)
                assert errors["max_original_direction_error_degrees"] <= result["rule"]["line_join_angle_degrees"]+1e-8
            elif geometry["geometry_type"] == "CIRCULAR_ARC":
                assert geometry["fitting"]["success"]
                assert errors["normalized_rms"] <= result["rule"]["arc_normalized_rms_max"]
                assert errors["radial_rms"] <= errors["initial_radial_rms"]+1e-8
                assert errors["max_radial_deviation"] <= result["rule"]["arc_max_radial_error_pdf_pt"]*scale+1e-8
                maximum = _radial_maximum(geometry, primitives, edges)
                assert math.isclose(maximum, errors["max_radial_deviation"], abs_tol=1e-6)
                assert math.isclose(errors["normalized_rms"], errors["radial_rms"]/n["radius"], abs_tol=1e-12)
                assert math.isclose(geometry["pdf_page"]["errors"]["radial_rms"]*scale,
                                    errors["radial_rms"], abs_tol=1e-10)
                rms_differences.append(_radial_audit(geometry, primitives))
            else:
                assert geometry["geometry_type"] == "RECTANGLE"
                corners = np.asarray(n["corners"])
                sides = np.roll(corners, -1, axis=0)-corners
                assert abs(float(np.dot(sides[0], sides[1]))) < 1e-6
                np.testing.assert_allclose(transformed(corners), pdf["corners"], atol=1e-8, rtol=0)
                assert errors["max_boundary_deviation"] <= result["rule"]["line_max_error_pdf_pt"]*scale+1e-8
        assert index == result["source_primitive_to_canonical_ids"]
        assert set(result["unresolved_primitive_ids"]) == {pid for pid, ids in index.items() if not ids}
        assert set(result["multiple_hypothesis_primitive_ids"]) == {pid for pid, ids in index.items() if len(ids) > 1}
        for attempt in result["unresolved_hypothesis_attempts"]:
            assert attempt["status"] == attempt["fit"]["status"] == "UNRESOLVED"
            assert attempt["fit"]["reasons"] and set(attempt["source_primitive_ids"]) <= primitives.keys()
            np.testing.assert_allclose(transformed(attempt["native"]["original_points"]),
                                       attempt["pdf_page"]["original_points"], atol=1e-8, rtol=0)
        original_scopes = {(a["anchor"]["observation_id"], s["radius_multiplier"]): s
                           for a in source["anchors"] for s in a["ranges"]}
        assert len(result["scopes"]) == 54
        for scope in result["scopes"]:
            key = scope["observation_id"], scope["radius_multiplier"]
            assert scope["original_element_ids"] == original_scopes[key]["element_ids"]
            pids = set(scope["original_element_ids"])
            touching = {gid for pid in pids for gid in index[pid]}
            complete = {gid for gid in touching if set(by_id[gid]["source_primitive_ids"]) <= pids}
            assert set(scope["complete_support_canonical_ids"]) == complete
            assert set(scope["partial_support_canonical_ids"]) == touching-complete
            expected_rows[(name, scope["marker"], scope["radius_multiplier"])] = len(complete)
        summary["drawings"][name] = {
            "models_checked": len(models), "geometry_counts": dict(Counter(g["geometry_type"] for g in models)),
            "original_edges_checked": len(edges), "original_primitives_accounted_for": len(index),
            "source_contacts_checked": len(result["topology"]["straight_edge_contacts"]),
            "unresolved_attempts_checked": len(result["unresolved_hypothesis_attempts"]),
            "arc_rms_independently_integrated": len(rms_differences),
            "max_higher_order_quadrature_rms_difference_native": max(rms_differences, default=0.),
            "same_source_support_retained_by_type": dict(Counter(key[0] for key in retained)),
            "same_source_support_removed_by_type": dict(Counter(key[0] for key in removed)),
            "same_source_support_added_by_type": dict(Counter(key[0] for key in added)),
            "subdivided_rectangle_diagnostics": [
                {"source_edges": len(g["source_edge_ids"]), "parameters": g["native"]["parameters"],
                 "source_context_flags": g["source_context_flags"]}
                for g in models if g["geometry_type"] == "RECTANGLE" and len(g["source_points_native"]) > 5],
        }
        print(name, summary["drawings"][name], flush=True)
    rows = list(csv.DictReader((output / "range_summary.csv").open(encoding="utf-8-sig")))
    assert len(rows) == len(expected_rows) == 108
    for row in rows:
        key = row["drawing"], row["marker"], int(row["radius_multiplier"])
        assert sum(int(row[field]) for field in ("canonical_lines", "canonical_arcs", "rectangles")) == expected_rows[key]
    for path, digest in verification["protected_sha256"].items():
        assert _sha(Path(path)) == digest, path
    review_path = output / "visual_review.json"
    if review_path.exists():
        review = _load(review_path)
        for name in ("84a-reference", "84a-target"):
            source = _load(SOURCE / name / "geometry_parsing.json")
            assert set(review["reviewed_markers"][name]) == {
                a["anchor"]["visualization_marker"] for a in source["anchors"]}
        summary["visual_review_manifest_sha256"] = _sha(review_path)
        summary["reviewed_images_sha256"] = {name: _sha(output / name) for name in review["reviewed_images"]}
    _write(output / "mathematical_audit.json", summary)
    verification["status"] = ("VERIFIED_MATHEMATICAL_MODELS_WITH_NONEXHAUSTIVE_VISUAL_REVIEW"
                              if review_path.exists() else "VERIFIED_MATHEMATICAL_MODELS_VISUAL_REVIEW_PENDING")
    verification["auditor_sha256"] = summary["auditor_sha256"]
    verification["result_sha256"] = {
        str(path.relative_to(output)): _sha(path) for path in output.rglob("*")
        if path.is_file() and path.name != "verification.json"}
    (output / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2, allow_nan=False),
                                            encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    audit(parser.parse_args().output)
