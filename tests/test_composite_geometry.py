from copy import deepcopy
import math
import unittest

import numpy as np

from floorplan_change.composite_geometry import (
    CompositeAnalysis, arc_leaf_features, containment, geometry_bbox, geometry_distance,
    geometry_points, intersections, parallel_features, support_groups,
)
from floorplan_change.geometry_canonicalization import canonicalize
from tests.test_geometry_canonicalization import vectors


def swing_data(transform=None, subdivide=False, frame=True, cubic=True):
    k = 4*(math.sqrt(2)-1)/3
    control = 80*np.array([[1, 0], [1, k], [k, 1], [0, 1]])
    lines = [np.array([[0., 0.], [80., 0.]])]
    if frame:
        lines.append(np.array([[0, -8], [0, 0]]))
    if subdivide:
        lines = [np.array([a+(b-a)*t, a+(b-a)*(t+.25)])
                 for a, b in lines for t in (0., .25, .5, .75)]
    if not cubic:
        lines[0][1, 0] -= .2
        angles = np.linspace(0, math.pi/2, 14)
        p = 80*np.c_[np.cos(angles), np.sin(angles)]
        lines.extend(np.array([a, b]) for a, b in zip(p[:-1], p[1:]))
    if transform is not None:
        lines = [transform(p) for p in lines]
        control = transform(control)
    return vectors(lines=[p.tolist() for p in lines], curves=[control.tolist()] if cubic else [])


def analyze(data, radius=5):
    canonical = canonicalize(data)
    engine = CompositeAnalysis(canonical)
    scope = {"complete_support_canonical_ids": list(engine.models), "partial_support_canonical_ids": []}
    return canonical, engine, engine.analyze_scope(scope, radius)


class CompositeGeometryTests(unittest.TestCase):
    def test_swing_features_preserve_partial_and_complete_context_without_mutation(self):
        data = swing_data()
        before = deepcopy(data)
        canonical, engine, result = analyze(data)
        self.assertEqual(data, before)
        hypothesis = next(p for p in result["patterns"] if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF")
        self.assertEqual(len(hypothesis["roles"]["leaf"]), 1)
        self.assertEqual(hypothesis["support_status"], "COMPLETE_GEOMETRIC_SUPPORT_NOT_OBJECT")
        feature = hypothesis["normalized_feature_vector"]
        self.assertAlmostEqual(feature["length_ratio"], 1, delta=.001)
        self.assertLess(feature["pivot_error"], .001)
        self.assertLess(feature["arc_endpoint_error"], .001)
        self.assertIsNone(hypothesis["grounded_object_id"])
        self.assertTrue(engine.relations)
        partial = analyze(swing_data(frame=False))[2]
        self.assertTrue(any("NO_PIVOT_FRAME_CONTACT_EVIDENCE" in p["unresolved_reasons"]
                            for p in partial["patterns"] if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF"))
        curve_only = vectors(curves=[data["primitives"]["frame:curve:0"]["control_native"]])
        self.assertEqual(analyze(curve_only)[2]["patterns"][0]["pattern_hypothesis"], "ARC_ONLY_PARTIAL")
        self.assertEqual(canonical["version"], "geometry_canonicalization/1.1")

    def test_feature_covariance_translation_rotation_scaling_reflection_and_subdivision(self):
        original = analyze(swing_data())[2]
        expected = next(p["normalized_feature_vector"] for p in original["patterns"]
                        if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF")
        for angle, scale, reflected in ((0, 1, False), (37, 3, False), (123, .5, True)):
            a = math.radians(angle)
            matrix = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            if reflected:
                matrix = matrix@np.diag([-1, 1])
            for subdivide in (False, True):
                result = analyze(swing_data(lambda p: p@matrix.T*scale+[1e5, -2e5], subdivide), 5*scale)[2]
                feature = next(p["normalized_feature_vector"] for p in result["patterns"]
                               if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF")
                for field in ("length_ratio", "pivot_error", "arc_endpoint_error",
                              "radial_angle_error_degrees", "sweep_degrees",
                              "arc_normalized_fitting_residual"):
                    self.assertAlmostEqual(feature[field], expected[field], places=7, msg=field)
                self.assertAlmostEqual(feature["handed_leaf_to_other_arc_endpoint_sine"],
                                       expected["handed_leaf_to_other_arc_endpoint_sine"]*(-1 if reflected else 1), places=7)
                self.assertAlmostEqual(abs(feature["signed_sweep_degrees"]), expected["sweep_degrees"], places=7)

    def test_bezier_and_polyline_patterns_use_identical_feature_schema(self):
        a = next(p for p in analyze(swing_data())[2]["patterns"] if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF")
        b = next(p for p in analyze(swing_data(cubic=False))[2]["patterns"] if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF")
        fa, fb = a["normalized_feature_vector"], b["normalized_feature_vector"]
        self.assertEqual(set(fa), set(fb))
        for field in ("length_ratio", "pivot_error", "arc_endpoint_error"):
            self.assertAlmostEqual(fa[field], fb[field], delta=.003)

    def test_interior_radial_line_is_not_misreported_as_endpoint_match(self):
        canonical, _, _ = analyze(swing_data(frame=False))
        arc = next(g for g in canonical["geometries"] if g["geometry_type"] == "CIRCULAR_ARC")
        line = next(g for g in canonicalize(vectors(lines=[[[-80, 0], [160, 0]]]))["geometries"]
                    if g["geometry_type"] == "LINE")
        features = arc_leaf_features(arc, line)
        self.assertGreater(features["pivot_error"], .99)
        self.assertGreater(features["length_ratio"], 2.9)
        self.assertLess(features["center_to_leaf_geometry_over_radius"], .001)
        invalid = deepcopy(arc)
        invalid["native"]["parameters"]["radius"] = 0
        with self.assertRaisesRegex(ValueError, "positive radius"):
            arc_leaf_features(invalid, line)

    def test_rectangle_leaf_uses_observed_boundary_without_inventing_line_model(self):
        data = swing_data()
        control = data["primitives"]["frame:curve:0"]["control_native"]
        rectangle = [[0, 0], [3, 0], [3, 80], [0, 80]]
        source = vectors(lines=[[[-8, 0], [0, 0]]], curves=[control], quads=[rectangle])
        for reflect in (False, True):
            current = deepcopy(source)
            if reflect:
                for p in current["primitives"].values():
                    if p["segments_native"]:
                        p["segments_native"] = (np.asarray(p["segments_native"])*[-1, 1]).tolist()
                    if p["control_native"] is not None:
                        p["control_native"] = (np.asarray(p["control_native"])*[-1, 1]).tolist()
            canonical, _, result = analyze(current)
            radial = [p for p in result["patterns"] if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF"]
            self.assertTrue(radial)
            feature = radial[0]["normalized_feature_vector"]
            self.assertEqual(feature["leaf_canonical_geometry_type"], "RECTANGLE")
            self.assertIsNotNone(feature["leaf_boundary_side_index"])
            self.assertAlmostEqual(feature["length_ratio"], 1, delta=.001)
            self.assertAlmostEqual(feature["leaf_thickness_over_radius"], 3/80, delta=.001)
            self.assertEqual(sum(g["geometry_type"] == "LINE" for g in canonical["geometries"]), 1)

    def test_analytic_arc_support_not_full_circle_and_interior_tangency_distance(self):
        canonical = canonicalize(swing_data(frame=False))
        arc = next(g for g in canonical["geometries"] if g["geometry_type"] == "CIRCULAR_ARC")
        line = canonicalize(vectors(lines=[[[55, 55], [65, 65]]]))["geometries"][0]
        distance, hits, _ = geometry_distance(arc, line, 1e-7)
        self.assertEqual(distance, 0)
        self.assertTrue(hits)
        wrong_quadrant = canonicalize(vectors(lines=[[[-100, 0], [-60, 0]]]))["geometries"][0]
        self.assertFalse(intersections(arc, wrong_quadrant, 1e-7)[0])
        self.assertGreater(geometry_distance(arc, wrong_quadrant, 1e-7)[0], 50)
        self.assertGreater(geometry_bbox(arc)[2], 79)
        tangent = canonicalize(vectors(lines=[[[90, 40], [40, 90]]]))["geometries"][0]
        expected = 130/math.sqrt(2)-arc["native"]["parameters"]["radius"]
        center = np.asarray(arc["native"]["parameters"]["center"])
        expected -= float(np.sum(center))/math.sqrt(2)
        self.assertAlmostEqual(geometry_distance(arc, tangent, 1e-7)[0], abs(expected), places=5)

    def test_parallel_repetition_connectors_enclosure_and_transformed_features(self):
        lines = [[[0, y], [100, y]] for y in (0, 3, 6, 9)]
        lines.extend([[[0, 0], [0, 9]], [[100, 0], [100, 9]]])
        data = vectors(lines=lines, quads=[[[-1, -1], [101, -1], [101, 10], [-1, 10]]])
        canonical, _, result = analyze(data, 10)
        group = next(p for p in result["patterns"] if p["pattern_hypothesis"] == "PARALLEL_ASSEMBLY"
                     and p["normalized_feature_vector"]["line_count"] == 4)
        feature = group["normalized_feature_vector"]
        self.assertEqual(feature["repetition_interval_ratios"], [1., 1., 1.])
        self.assertEqual(len(feature["orthogonal_connectors"]), 2)
        rectangle = next(p for p in result["patterns"] if p["pattern_hypothesis"] == "RECTANGULAR_ENCLOSURE")
        self.assertTrue(rectangle["normalized_feature_vector"]["strict_interior_line_ids"])
        rails = [g for g in canonical["geometries"] if g["canonical_geometry_id"] in group["roles"]["rails"]]
        for angle, scale, reflect in ((37, 3, False), (123, .5, True)):
            a = math.radians(angle)
            matrix = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            if reflect:
                matrix = matrix@np.diag([-1, 1])
            changed = []
            for g in rails:
                item = deepcopy(g)
                p = item["native"]["parameters"]
                p["start"], p["end"] = (geometry_points(g)@matrix.T*scale+[1e4, -1e4]).tolist()
                p["length"] *= scale
                changed.append(item)
            measured = parallel_features(changed)
            for field in ("length_ratios", "repetition_interval_ratios",
                          "gap_intervals_over_longest_length", "interval_coefficient_of_variation"):
                np.testing.assert_allclose(measured[field], feature[field], atol=1e-10)

    def test_shared_source_not_removed_partial_scope_and_context_nodes_retained(self):
        data = swing_data()
        canonical = canonicalize(data)
        engine = CompositeAnalysis(canonical)
        ids = list(engine.models)
        arc = next(gid for gid in ids if engine.models[gid]["geometry_type"] == "CIRCULAR_ARC")
        result = engine.analyze_scope({"complete_support_canonical_ids": [gid for gid in ids if gid != arc],
                                       "partial_support_canonical_ids": [arc]}, 5)
        self.assertFalse(any(arc in p["constituent_canonical_geometry_ids"] for p in result["patterns"]))
        self.assertEqual(result["partial_support_canonical_ids"], [arc])
        marked = deepcopy(canonical)
        next(g for g in marked["geometries"] if g["canonical_geometry_id"] == arc)["source_context_flags"] = ["ANNOTATION"]
        result = CompositeAnalysis(marked).analyze_scope(
            {"complete_support_canonical_ids": ids, "partial_support_canonical_ids": []}, 5)
        self.assertIn(arc, result["context_excluded_from_combinations_ids"])
        patterns = [
            {"composite_pattern_id": "a", "constituent_canonical_geometry_ids": ["x"], "source_primitive_ids": ["p"]},
            {"composite_pattern_id": "b", "constituent_canonical_geometry_ids": ["y"], "source_primitive_ids": ["p"]},
            {"composite_pattern_id": "c", "constituent_canonical_geometry_ids": ["z"], "source_primitive_ids": ["p", "q"]},
        ]
        result = support_groups(patterns)
        self.assertEqual(len(patterns), 3)
        self.assertEqual(result["different_models_same_primitive_support_pair_count"], 1)
        self.assertEqual(result["partially_shared_primitive_support_pair_count"], 2)
        broken = deepcopy(canonical)
        broken["geometries"][0]["frame_id"] = "another-drawing"
        with self.assertRaisesRegex(ValueError, "mixed"):
            CompositeAnalysis(broken)

    def test_oriented_containment_uses_arc_extrema_not_only_endpoints(self):
        canonical = canonicalize(swing_data(frame=False))
        arc = next(g for g in canonical["geometries"] if g["geometry_type"] == "CIRCULAR_ARC")
        frame = canonicalize(vectors(quads=[[[-1, -1], [81, -1], [81, 81], [-1, 81]]]))["geometries"]
        rectangle = next(g for g in frame if g["geometry_type"] == "RECTANGLE")
        self.assertTrue(containment(rectangle, arc, 1e-7)["contained"])
        moved = deepcopy(rectangle)
        p = moved["native"]["parameters"]
        p["corners"] = (np.asarray(p["corners"])+[20, 0]).tolist()
        self.assertFalse(containment(moved, arc, 1e-7)["contained"])


if __name__ == "__main__":
    unittest.main()
