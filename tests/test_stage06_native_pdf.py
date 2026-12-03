import unittest

import numpy as np

from comparison_validation.stage06_native_pdf.native_pdf import (
    clip_segment, flatten_curve, line_correspondences, support_difference,
)


class NativePDFSupportTests(unittest.TestCase):
    def test_segment_clipping_preserves_both_sides_of_concave_roi(self):
        roi = np.array([[0, 0], [4, 0], [4, 4], [3, 4], [3, 1],
                        [1, 1], [1, 4], [0, 4]], dtype=float)
        parts = clip_segment([-1, 2], [5, 2], roi)
        np.testing.assert_allclose(parts, [[[0, 2], [1, 2]], [[3, 2], [4, 2]]])

    def test_curve_approximation_preserves_endpoints_and_shape(self):
        points = [[0, 0], [0, 10], [10, 10], [10, 0]]
        result = np.asarray(flatten_curve(points, tolerance=.25))
        np.testing.assert_allclose(result[[0, -1]], [points[0], points[-1]])
        self.assertGreater(result[:, 1].max(), 7)
        self.assertGreater(len(result), 3)

    def test_support_tolerance_preserves_distant_parallel_line(self):
        ref = np.zeros((15, 15), bool)
        target = np.zeros_like(ref)
        ref[3, 2:12] = True
        target[3, 2:7] = True
        target[3, 7:12] = True
        target[7, 2:12] = True
        removed, added = support_difference(ref, target, np.ones_like(ref), tolerance=1)
        self.assertFalse(removed.any())
        self.assertTrue(added[7, 2:12].all())

    def test_support_preserves_wide_opening(self):
        ref = np.zeros((15, 15), bool)
        target = np.zeros_like(ref)
        ref[7, 1:14] = True
        target[7, 1:4] = True
        target[7, 11:14] = True
        removed, _ = support_difference(ref, target, np.ones_like(ref), tolerance=1)
        self.assertTrue(removed[7, 5:10].all())

    def test_line_correspondence_is_direction_independent_and_preserves_ambiguity(self):
        def line(identifier, a, b):
            return {"observation_id": identifier, "primitive_type": "l",
                    "comparison_clipped_segments": [[a, b]]}
        ref = [line("r", [0, 0], [8, 0])]
        target = [line("t1", [8, 0], [0, 0]), line("t2", [0, 0], [8, 0]),
                  line("parallel", [0, 3], [8, 3])]
        links = line_correspondences(ref, target)
        self.assertEqual({x["target_observation_id"] for x in links}, {"t1", "t2"})
        self.assertTrue(all(x["correspondence_status"] == "ONE_TO_MANY" for x in links))
        self.assertEqual(next(x for x in links if x["target_observation_id"] == "t1")["endpoint_order"], "REVERSED")


if __name__ == "__main__":
    unittest.main()
