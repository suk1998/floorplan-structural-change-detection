from copy import deepcopy
import math
import unittest

import numpy as np

from comparison_validation.audit_composite_geometry import _transform
from floorplan_change.composite_geometry import arc_leaf_features
from floorplan_change.scale_aware_geometry import (
    TAUS, analyze_pair, joint_correspondences, threshold_state,
)


def models(radius=1., start=(0., 0.), end=(1., 0.)):
    arc = {"geometry_type": "CIRCULAR_ARC", "native": {"parameters": {
        "center": [0., 0.], "radius": radius, "start_angle_degrees": 0.,
        "signed_sweep_degrees": 90., "rotation_direction": "CLOCKWISE_Y_DOWN"},
        "errors": {"normalized_rms": .0001, "max_radial_deviation": .0002*radius}}}
    line = {"geometry_type": "LINE", "native": {"parameters": {
        "start": list(start), "end": list(end)}, "errors": {"max_deviation": 0.}}}
    return arc, line


def measured(arc, leaf, side=None):
    features = arc_leaf_features(arc, leaf, side)
    features["arc_leaf_gap_over_radius"] = 0.
    return analyze_pair(arc, leaf, features, side, 2.)


class ScaleAwareGeometryTests(unittest.TestCase):
    def test_interior_segment_contact_does_not_imply_joint_endpoint_match(self):
        arc, line = models(10., (-10., 0.), (20., 0.))
        result = measured(arc, line)
        self.assertEqual(result["experiments"]["A"]["status"], "RETAINED")
        self.assertEqual(result["experiments"]["B4"]["status"], "RETAINED")
        self.assertEqual(result["experiments"]["D"]["status"], "RELATION_INCONSISTENT")
        self.assertEqual(result["experiments"]["E4"]["status"], "RELATION_INCONSISTENT")
        self.assertTrue(result["center_projects_strictly_inside_leaf"])

    def test_four_correspondences_do_not_combine_independent_endpoint_minima(self):
        arc, line = models(1., (.5, 0.), (10., 0.))
        result = joint_correspondences(arc, line)
        self.assertEqual(len(result["correspondences"]), 4)
        self.assertEqual(result["independent_minimum_required_tau_invalid_correspondence"], .5)
        chosen = next(x for x in result["correspondences"] if x["mapping_id"] == result["plot_mapping_id"])
        self.assertEqual(chosen["joint_required_tau"], 9.)
        for record in result["correspondences"]:
            self.assertNotEqual(record["pivot_endpoint_index"], record["distal_endpoint_index"])
        self.assertEqual(measured(arc, line)["experiments"]["E6"]["status"], "RELATION_INCONSISTENT")

    def test_multiple_valid_correspondences_are_preserved(self):
        arc, line = models(1., (.5, 0.), (.5, .2))
        result = measured(arc, line)["experiments"]["E6"]
        self.assertEqual(result["status"], "MULTIPLE_ALTERNATIVES")
        self.assertGreater(len(result["valid_mapping_ids"]), 1)

    def test_relative_features_covary_under_translation_rotation_scale_and_reflection(self):
        arc, line = models(10., (.02, .03), (10.01, .04))
        original = joint_correspondences(arc, line)
        before = deepcopy((arc, line))
        for degrees, scale, reflected in ((0, 1, False), (37, 3, False), (123, .25, True)):
            a = math.radians(degrees)
            matrix = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            if reflected:
                matrix = matrix@np.diag([-1, 1])
            shifted = [_transform(g, matrix, scale, np.array([1e7, -2e7])) for g in (arc, line)]
            current = joint_correspondences(*shifted)
            self.assertEqual(current["plot_mapping_id"], original["plot_mapping_id"])
            for expected, actual in zip(original["correspondences"], current["correspondences"]):
                for key in ("pivot_error", "distal_error", "length_error", "radial_angle_error_degrees"):
                    self.assertAlmostEqual(expected[key], actual[key], delta=1e-6)
                self.assertAlmostEqual(actual["signed_radial_sine"],
                                       expected["signed_radial_sine"]*(-1 if reflected else 1), delta=1e-7)
        self.assertEqual((arc, line), before)

    def test_absolute_decision_not_scale_invariant_while_relative_condition_is(self):
        decisions = []
        for scale in (1., 100.):
            arc, leaf = models(10.*scale, (0., .05*scale), (10.*scale, .05*scale))
            record = joint_correspondences(arc, leaf)["correspondences"][0]
            decisions.append(threshold_state([record["pivot_distance_native"]], 1.25, 1e-7))
            self.assertAlmostEqual(record["pivot_error"], .005)
        self.assertEqual(decisions, ["RETAINED", "RELATION_INCONSISTENT"])

    def test_resolution_boundary_and_invalid_denominator_are_explicit(self):
        self.assertEqual(threshold_state([1.], 1., 1e-7), "NUMERICALLY_UNRESOLVED")
        self.assertEqual(threshold_state([0.], 1e-9, 1e-7), "NUMERICALLY_UNRESOLVED")
        arc, line = models(0.)
        result = joint_correspondences(arc, line)
        self.assertEqual(result["status"], "NUMERICALLY_UNRESOLVED")
        self.assertEqual(result["correspondences"], [])
        with self.assertRaises(ValueError):
            threshold_state([float("nan")], 1., 1e-7)

    def test_rectangle_boundary_and_source_endpoint_reversal(self):
        arc, _ = models()
        rectangle = {"geometry_type": "RECTANGLE", "native": {"parameters": {
            "corners": [[0., 0.], [1., 0.], [1., .05], [0., .05]]}, "errors": {}}}
        result = measured(arc, rectangle, 0)
        self.assertEqual(result["leaf_geometry_type"], "RECTANGLE")
        self.assertAlmostEqual(result["leaf_thickness_over_radius"], .05)
        self.assertEqual(result["experiments"]["E0"]["status"], "RETAINED")
        arc, reversed_line = models(1., (1., 0.), (0., 0.))
        opposite = measured(arc, reversed_line)
        self.assertEqual(opposite["plot_mapping_id"], "p1-a0")
        self.assertEqual(opposite["experiments"]["E0"]["status"], "RETAINED")

    def test_bounded_and_relative_match_on_frozen_input_f_is_not_an_extra_filter(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            arc, line = models(.2, tuple(rng.uniform(-.3, .3, 2)), tuple(rng.uniform(-.3, .3, 2)))
            result = measured(arc, line)
            for i, _ in enumerate(TAUS):
                self.assertEqual(result["experiments"][f"B{i}"]["status"],
                                 result["experiments"][f"C{i}"]["status"])
                self.assertEqual(result["experiments"][f"E{i}"]["status"],
                                 result["experiments"][f"F{i}"]["status"])
            self.assertTrue(all(x["necessary_conditions_consistent"] for x in result["correspondences"]))

    def test_collinear_primitive_subdivision_preserves_joint_geometry(self):
        from tests.test_composite_geometry import analyze, swing_data
        results = []
        for subdivide in (False, True):
            _, engine, observed = analyze(swing_data(subdivide=subdivide))
            p = next(p for p in observed["patterns"] if p["pattern_hypothesis"] == "RADIAL_ARC_LEAF")
            arc, leaf = (engine.models[p["roles"][role][0]] for role in ("arc", "leaf"))
            results.append(joint_correspondences(arc, leaf))
        for a, b in zip(results[0]["correspondences"], results[1]["correspondences"]):
            for key in ("pivot_error", "distal_error", "length_error", "radial_angle_error_degrees"):
                self.assertAlmostEqual(a[key], b[key], places=9)

    def test_retention_denominators_separate_unresolved_and_unevaluated(self):
        from comparison_validation.run_scale_aware_geometry import summary
        states = ["RETAINED", "MULTIPLE_ALTERNATIVES", "RELATION_INCONSISTENT", "NUMERICALLY_UNRESOLVED"]
        pairs = {str(i): {"experiments": {"E0": {"status": state, "approximation_sensitive": None}}}
                 for i, state in enumerate(states)}
        candidates = [{"joint_record_id": key, "support_status": "PARTIAL_SUPPORT"} for key in pairs]
        candidates.append({"joint_record_id": None, "support_status": "UNCHANGED"})
        result = summary(candidates, pairs, "E0")
        self.assertAlmostEqual(result["retention_rate_evaluated"], 2/3)
        self.assertAlmostEqual(result["retained_over_all"], 2/5)
        self.assertAlmostEqual(result["not_rejected_over_all"], 4/5)
        self.assertEqual(result["numerically_unresolved"], 1)
        self.assertEqual(result["partial_support_retained"], 2)


if __name__ == "__main__":
    unittest.main()
