import copy
import unittest

import numpy as np

from comparison_validation.stage06_text_change.text_change import (
    associate_repeated_views, local_visual_masks, project_observations,
    observation_coverage, spatial_correspondence, text_relation,
)
from floorplan_change.contracts import CoordinateFrame, CoordinateTransform


def obs(identifier, role, box, text, engine="v5"):
    x1, y1, x2, y2 = box
    return {"observation_id": identifier, "frame_role": role, "frame_id": role,
            "coordinate_id": role + ":native", "engine_id": engine,
            "source_view": "FULL_ROI", "native_bbox_xyxy_edge": box,
            "native_polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            "raw_text": text}


class Task06TextTests(unittest.TestCase):
    def setUp(self):
        r = CoordinateFrame("REFERENCE:native", "REFERENCE", "NATIVE", 100, 100, "PIXEL", "PIXEL_EDGE")
        t = CoordinateFrame("TARGET:native", "TARGET", "NATIVE", 100, 100, "PIXEL", "PIXEL_EDGE")
        self.transform = CoordinateTransform("translate", r, t, np.array(
            [[1, 0, 3], [0, 1, 2], [0, 0, 1.]]), "test")
        self.mask = np.ones((100, 100), dtype=bool)

    def test_projection_preserves_native_and_sources(self):
        source = [obs("r", "REFERENCE", [10, 10, 20, 20], "1")]
        original = copy.deepcopy(source)
        projected = project_observations(associate_repeated_views(source), self.transform, self.mask)
        self.assertEqual(source, original)
        self.assertEqual(projected[0]["comparison_bbox"], [13, 12, 23, 22])
        self.assertEqual(projected[0]["source_observations"], source)

    def test_same_location_different_value_and_repeated_distant_number(self):
        source = [obs("r", "REFERENCE", [10, 10, 20, 20], "2"),
                  obs("t", "TARGET", [13, 12, 23, 22], "1"),
                  obs("far", "TARGET", [70, 70, 80, 80], "2")]
        groups = project_observations(associate_repeated_views(source), self.transform, self.mask)
        links, status = spatial_correspondence(groups)
        self.assertEqual([(x["reference_id"], x["target_id"]) for x in links], [("r", "t")])
        self.assertEqual(links[0]["status"], "ONE_TO_ONE")
        self.assertIn({"observation_id": "far", "status": "UNMATCHED_TARGET"}, status)
        self.assertEqual(text_relation("2", "1"), "NUMERIC_CHANGED_REVIEW")
        self.assertEqual(text_relation(" 2 ", "2"), "SAME_OBSERVED_TEXT")

    def test_split_merge_and_uncomparable(self):
        source = [obs("r", "REFERENCE", [10, 10, 30, 20], "AB"),
                  obs("a", "TARGET", [13, 12, 23, 22], "A"),
                  obs("b", "TARGET", [23, 12, 33, 22], "B"),
                  obs("outside", "TARGET", [80, 80, 90, 90], "C")]
        self.mask[80:90, 80:90] = False
        groups = project_observations(associate_repeated_views(source), self.transform, self.mask)
        links, statuses = spatial_correspondence(groups)
        self.assertEqual([link["status"] for link in links], ["ONE_TO_MANY", "ONE_TO_MANY"])
        self.assertIn({"observation_id": "outside", "status": "NOT_COMPARABLE"}, statuses)
        self.assertEqual(text_relation("AB", "A"), "PARTIAL_OR_CHANGED_REVIEW")

    def test_empty_and_ambiguous_values_remain_uncertain(self):
        self.assertEqual(text_relation("", "1"), "RECOGNITION_UNAVAILABLE")
        self.assertEqual(text_relation("1,220", "1,240"), "AMBIGUOUS_SEPARATOR_REVIEW")

    def test_wrong_frame_cannot_be_projected(self):
        source = obs("r", "REFERENCE", [10, 10, 20, 20], "1")
        source["frame_id"] = "other"
        with self.assertRaises(ValueError):
            project_observations(associate_repeated_views([source]), self.transform, self.mask)

    def test_small_stroke_and_empty_ocr_independent_visual(self):
        reference = np.full((30, 30, 3), 255, np.uint8)
        target = reference.copy()
        target[12:15, 13:15] = 0
        masks = local_visual_masks(reference, target, np.ones((30, 30), bool))
        for added, removed in masks.values():
            self.assertTrue(added.any())
            self.assertFalse(removed.any())
        self.assertEqual(text_relation("", ""), "RECOGNITION_UNAVAILABLE")

    def test_visual_coverage_restricts_comparable_and_skips_unavailable(self):
        groups = [{"comparison_polygon": [[2, 2], [6, 2], [6, 6], [2, 6]],
                   "comparison_status": "COMPARABLE_REVIEW"},
                  {"comparison_polygon": [[8, 8], [10, 8], [10, 10], [8, 10]],
                   "comparison_status": "NOT_COMPARABLE"}]
        comparable = np.ones((12, 12), bool)
        comparable[3, 3] = False
        coverage = observation_coverage(groups, (12, 12), comparable)
        self.assertTrue(coverage[2, 2])
        self.assertFalse(coverage[3, 3])
        self.assertFalse(coverage[9, 9])

    def test_no_transitive_duplicate_merging(self):
        items = [obs("a", "REFERENCE", [0, 0, 10, 10], "A"),
                 obs("b", "REFERENCE", [1, 0, 11, 10], "B"),
                 obs("c", "REFERENCE", [2, 0, 12, 10], "C")]
        groups = associate_repeated_views(items)
        self.assertEqual(len(groups), 2)
        self.assertEqual(sum(len(g["source_observations"]) for g in groups), 3)


if __name__ == "__main__":
    unittest.main()
