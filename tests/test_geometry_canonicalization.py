from copy import deepcopy
import json
import math
import unittest

import numpy as np

from floorplan_change.geometry_canonicalization import (
    canonicalize, fit_circular_arc, fit_line, fit_rectangle,
)


def vectors(lines=(), curves=(), quads=(), scale=1):
    primitives = {}
    for i, points in enumerate(lines):
        pid = f"frame:path:{i}"
        primitives[pid] = {"kind": "l", "path_id": pid, "segments_native": [points],
                           "control_native": None, "context_flags": []}
    for i, control in enumerate(curves):
        pid = f"frame:curve:{i}"
        primitives[pid] = {"kind": "c", "path_id": pid, "segments_native": [],
                           "control_native": control, "context_flags": []}
    for i, corners in enumerate(quads):
        pid = f"frame:quad:{i}"
        primitives[pid] = {"kind": "qu", "path_id": pid,
                           "segments_native": [[corners[j], corners[(j+1) % 4]] for j in range(4)],
                           "control_native": None, "context_flags": []}
    for pid, p in primitives.items():
        p["existing_segment_ids"] = [pid+f":original:{i}" for i in range(len(p["segments_native"]))]
    return {"frame": {"frame_id": "frame", "render_scale": scale, "pdf_metadata": {
        "native_to_page": {"matrix": [[1/scale, 0, 0], [0, 1/scale, 0], [0, 0, 1]]}}},
        "primitives": primitives}


class CanonicalizationTests(unittest.TestCase):
    def test_fragmented_and_single_lines_match_and_keep_crossing_topology(self):
        data = vectors([[[0, 0], [5, 0]], [[5, 0], [10, 0]], [[5, -3], [5, 3]]])
        before = deepcopy(data)
        result = canonicalize(data)
        self.assertEqual(data, before)
        merged = [g for g in result["geometries"] if g["geometry_type"] == "LINE" and len(g["source_edge_ids"]) == 2]
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["native"]["parameters"]["length"], fit_line([[0, 0], [10, 0]])["parameters"]["length"])
        self.assertEqual(merged[0]["native"]["parameters"]["start"], [0., 0.])
        self.assertEqual(merged[0]["native"]["parameters"]["end"], [10., 0.])
        self.assertEqual(len(result["topology"]["source_edges"]), 3)
        self.assertEqual(len(result["topology"]["straight_edge_contacts"]), 2)
        graph = result["topology"]["source_edges"]
        self.assertEqual(graph[0]["endpoint_node_ids"][1], graph[1]["endpoint_node_ids"][0])

    def test_cubic_and_polyline_share_circle_parameters(self):
        k = 4*(math.sqrt(2)-1)/3
        control = np.array([[1, 0], [1, k], [k, 1], [0, 1]])*80
        t = np.linspace(0, 1, 25)[:, None]
        samples = (1-t)**3*control[0]+3*(1-t)**2*t*control[1]+3*(1-t)*t*t*control[2]+t**3*control[3]
        angle = np.linspace(0, math.pi/2, 14)
        poly = 80*np.c_[np.cos(angle), np.sin(angle)]
        cubic = fit_circular_arc(samples, 2, control)
        polygon = fit_circular_arc(poly, 2)
        self.assertEqual(cubic["status"], "ACCEPTED_HYPOTHESIS")
        self.assertEqual(polygon["status"], "ACCEPTED_HYPOTHESIS")
        np.testing.assert_allclose(cubic["parameters"]["center"], polygon["parameters"]["center"], atol=.03)
        self.assertAlmostEqual(cubic["parameters"]["radius"], polygon["parameters"]["radius"], delta=.03)

    def test_no_short_edge_cutoff_and_arc_direction(self):
        angle = np.linspace(0, math.pi/2, 14)
        points = 20*np.c_[np.cos(angle), np.sin(angle)]
        result = canonicalize(vectors(list(zip(points[:-1].tolist(), points[1:].tolist()))))
        arc = next(g for g in result["geometries"] if g["geometry_type"] == "CIRCULAR_ARC")
        self.assertEqual(len(arc["source_edge_ids"]), 13)
        self.assertAlmostEqual(arc["native"]["parameters"]["radius"], 20)
        reversed_fit = fit_circular_arc(points[::-1])
        self.assertLess(reversed_fit["parameters"]["signed_sweep_degrees"], 0)

    def test_explicit_and_four_lines_rotated_rectangles_match(self):
        angle = math.radians(37)
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        points = np.array([[0, 0], [30, 0], [30, 20], [0, 20]])@rotation.T+[100, -20]
        a = canonicalize(vectors(quads=[points.tolist()]))
        b = canonicalize(vectors(lines=[[points[i].tolist(), points[(i+1) % 4].tolist()] for i in range(4)]))
        ra = next(g for g in a["geometries"] if g["geometry_type"] == "RECTANGLE")
        rb = next(g for g in b["geometries"] if g["geometry_type"] == "RECTANGLE")
        np.testing.assert_allclose(ra["native"]["parameters"]["center"], rb["native"]["parameters"]["center"])
        self.assertAlmostEqual(ra["native"]["parameters"]["width"]*ra["native"]["parameters"]["height"], 600)
        for field in ("width", "height", "orientation_degrees"):
            self.assertAlmostEqual(ra["native"]["parameters"][field], rb["native"]["parameters"][field])
        np.testing.assert_allclose(ra["native"]["parameters"]["corners"], rb["native"]["parameters"]["corners"])

    def test_translation_rotation_and_scale_preserve_circle_and_normalized_errors(self):
        angles = np.linspace(0, math.pi/2, 14)
        points = 30*np.c_[np.cos(angles), np.sin(angles)]
        original = fit_circular_arc(points)
        angle = math.radians(123)
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        transformed = fit_circular_arc(points@rotation.T*3+[1e7, -2e7], 3)
        self.assertEqual(transformed["status"], original["status"])
        self.assertAlmostEqual(transformed["parameters"]["radius"]/3, 30, places=6)
        np.testing.assert_allclose(transformed["parameters"]["center"], [1e7, -2e7], atol=1e-6)
        self.assertAlmostEqual(transformed["errors"]["normalized_rms"], original["errors"]["normalized_rms"], places=8)
        line = fit_line(np.array([[0, 0], [10, 0], [30, 0]])@rotation.T*3+[1e7, -2e7], 3)
        self.assertEqual(line["status"], "ACCEPTED_HYPOTHESIS")
        self.assertAlmostEqual(line["parameters"]["length"]/3, 30)
        rectangle = np.array([[0, 0], [30, 0], [30, 20], [0, 20], [0, 0]])
        fitted = fit_rectangle(rectangle@rotation.T*3+[1e7, -2e7], 3)
        self.assertEqual(fitted["status"], "ACCEPTED_HYPOTHESIS")
        self.assertAlmostEqual(fitted["parameters"]["width"]/3, 30)
        self.assertAlmostEqual(fitted["parameters"]["height"]/3, 20)

    def test_nonarcs_and_wrong_merges_are_explicit_unresolved_hypotheses(self):
        angle = np.linspace(0, math.pi/2, 20)
        for points in (np.c_[100*np.cos(angle), 30*np.sin(angle)],
                       np.c_[np.linspace(0, 10, 20), np.zeros(20)],
                       [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]):
            with self.subTest(points=points):
                result = fit_circular_arc(points)
                self.assertEqual(result["status"], "UNRESOLVED")
                json.dumps(result, allow_nan=False)
        self.assertEqual(fit_line([[0, 0], [5, 1], [10, 0]])["status"], "UNRESOLVED")
        self.assertEqual(fit_line([[0, 0], [10, 0], [5, 0]])["status"], "UNRESOLVED")
        self.assertEqual(fit_rectangle([[0, 0], [10, 0], [12, 8], [0, 10], [0, 0]])["status"], "UNRESOLVED")

    def test_native_pdf_common_models_and_unresolved_source_preservation(self):
        data = vectors(lines=[[[0, 0], [20, 0]]], curves=[[[30, 0], [50, 0], [10, 20], [30, 20]]], scale=2)
        result = canonicalize(data)
        line = next(g for g in result["geometries"] if g["geometry_type"] == "LINE")
        self.assertEqual(line["pdf_page"]["parameters"]["length"], 10)
        self.assertIn("frame:curve:0", result["unresolved_primitive_ids"])
        self.assertTrue(result["unresolved_hypothesis_attempts"])
        json.dumps(result, allow_nan=False)

    def test_endpoint_tolerance_does_not_hide_original_direction_or_branch(self):
        data = vectors(lines=[[[0, 0], [1, 0]], [[1, .09], [2, 0]]])
        result = canonicalize(data)
        self.assertFalse(any(len(g["source_edge_ids"]) > 1 for g in result["geometries"]))
        self.assertTrue(any("ORIGINAL_SEGMENT_DIRECTION" in a["fit"]["reasons"]
                            for a in result["unresolved_hypothesis_attempts"]))
        branched = canonicalize(vectors(lines=[[[0, 0], [5, 0]], [[5, 0], [10, 0]],
                                               [[5, 0], [5, 3]]]))
        self.assertEqual(len(branched["topology"]["source_edges"]), 3)
        self.assertFalse(any(len(g["source_edge_ids"]) > 1 for g in branched["geometries"]))


if __name__ == "__main__":
    unittest.main()
