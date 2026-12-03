import unittest

import cv2
import numpy as np

from floorplan_change.symbol_observation import (
    SymbolObservationError,
    _sample_ellipse,
    _support_measurements,
    link_symbol_observations,
    make_symbol_crop_views,
    observe_symbols,
)
from floorplan_change.text_observation import map_view_polygon_to_native
from comparison_validation.stage06_ocr.symbol_probe import (
    _sample_recognition_groups,
)


class SymbolObservationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((800, 800, 3), 255, dtype=np.uint8)
        self.roi = np.ones((800, 800), dtype=bool)

    def _observe(self, image=None, roi=None):
        return observe_symbols(
            self.image if image is None else image,
            self.roi if roi is None else roi,
            frame_role="TARGET", frame_id="frame-target",
            coordinate_id="frame-target:native")

    def test_detects_different_circle_and_ellipse_scales(self):
        cv2.circle(self.image, (220, 260), 22, (0, 0, 0), 3)
        cv2.ellipse(self.image, (520, 510), (34, 25), 15,
                    0, 360, (0, 0, 0), 3)
        evidence = self._observe()
        hough = evidence["hough_observations"]
        ellipses = evidence["contour_ellipse_observations"]
        self.assertTrue(any(
            np.linalg.norm(np.asarray(item["native_center_xy"]) - [220, 260]) < 8
            for item in hough))
        self.assertTrue(any(
            item["circle_like"] and
            np.linalg.norm(np.asarray(item["native_center_xy"]) - [520, 510]) < 8
            for item in ellipses))

    def test_boundary_support_distinguishes_partial_arc_from_roi_truncation(self):
        edge = np.zeros((120, 120), dtype=np.uint8)
        cv2.ellipse(edge, (60, 60), (30, 30), 0, 0, 250, 255, 2)
        roi = np.ones((120, 120), dtype=bool)
        points = _sample_ellipse([60, 60], [60, 60], 0.)
        support = _support_measurements(points, edge, roi, 2.)
        self.assertLess(support["boundary_edge_support_fraction"], 1.)
        self.assertFalse(support["roi_truncated"])

    def test_boundary_support_fraction_never_exceeds_one_at_roi_edge(self):
        edge = np.zeros((120, 120), dtype=np.uint8)
        edge[:, 60:] = 255
        roi = np.zeros((120, 120), dtype=bool)
        roi[:, 60:] = True
        points = _sample_ellipse([60, 60], [60, 60], 0.)
        support = _support_measurements(points, edge, roi, 2.)
        self.assertLessEqual(support["boundary_edge_support_fraction"], 1.)
        self.assertLess(support["boundary_roi_visibility_fraction"], 1.)

    def test_roi_edge_truncation_is_retained_as_partial_observation(self):
        image = np.full((800, 800, 3), 255, dtype=np.uint8)
        cv2.circle(image, (400, 400), 36, (0, 0, 0), 3)
        roi = np.zeros((800, 800), dtype=bool)
        roi[:, 400:] = True
        evidence = self._observe(image, roi)
        observations = (
            evidence["hough_observations"] +
            evidence["contour_ellipse_observations"])
        self.assertTrue(any(
            item["roi_truncated"] for item in observations
            if np.linalg.norm(
                np.asarray(item["native_center_xy"]) - [400, 400]) < 12))

    def test_overlapping_line_is_recorded_as_possible_divider(self):
        cv2.circle(self.image, (400, 400), 36, (0, 0, 0), 3)
        cv2.line(self.image, (366, 400), (434, 400), (0, 0, 0), 3)
        evidence = self._observe()
        observations = (
            evidence["hough_observations"] +
            evidence["contour_ellipse_observations"])
        self.assertTrue(any(
            item["internal_dividers"] for item in observations
            if np.linalg.norm(
                np.asarray(item["native_center_xy"]) - [400, 400]) < 12))

    def test_hough_and_contour_links_preserve_both_observations(self):
        observations = [
            {"observation_id": "h", "source_method": "HOUGH_CIRCLE",
             "native_bbox_xyxy_edge": [10, 10, 30, 30]},
            {"observation_id": "e", "source_method": "CONTOUR_ELLIPSE",
             "native_bbox_xyxy_edge": [11, 11, 29, 29]},
        ]
        links = link_symbol_observations(observations)
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["observation_ids"], ["h", "e"])
        self.assertFalse(links[0]["observations_discarded"])

    def test_bounded_recognition_sample_preserves_unprocessed_geometry_groups(self):
        groups = []
        for method in ("HOUGH_CIRCLE", "CONTOUR_ELLIPSE"):
            for index in range(6):
                observation = {
                    "observation_id": method + str(index),
                    "source_method": method,
                    "native_center_xy": [index * 10., index * 12.],
                    "internal_dividers": ([{"candidate_status": "REVIEW"}]
                                          if index % 2 else []),
                }
                groups.append({"observations": [observation]})
        selected, deferred, strata = _sample_recognition_groups(groups, 2)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(deferred), 4)
        self.assertEqual(sum(
            item["candidate_group_count"] for item in strata.values()), 12)
        self.assertEqual(sum(
            item["selected_group_count"] for item in strata.values()), 8)

    def test_divider_based_crops_restore_native_coordinates(self):
        cv2.circle(self.image, (400, 400), 36, (0, 0, 0), 3)
        cv2.line(self.image, (366, 400), (434, 400), (0, 0, 0), 3)
        evidence = self._observe()
        candidate = next(
            item for item in evidence["hough_observations"]
            if np.linalg.norm(
                np.asarray(item["native_center_xy"]) - [400, 400]) < 12 and
            item["internal_dividers"])
        views = make_symbol_crop_views(self.image, self.roi, candidate)
        self.assertEqual(len(views), 4)
        for view in views:
            height, width = view.image.shape[:2]
            mapped = map_view_polygon_to_native(
                [[0., 0.], [width, 0.], [width, height], [0., height]], view)
            self.assertTrue(np.isfinite(mapped).all())
        self.assertEqual(views[2].method, "SYMBOL_UPPER_HALF_CROP")
        self.assertEqual(views[3].method, "SYMBOL_LOWER_HALF_CROP")

    def test_invalid_roi_fails_explicitly(self):
        with self.assertRaises(SymbolObservationError):
            self._observe(roi=np.zeros((800, 800), dtype=bool))


if __name__ == "__main__":
    unittest.main()
