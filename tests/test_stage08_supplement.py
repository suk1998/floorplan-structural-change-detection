import copy
import unittest

import cv2
import numpy as np

from floorplan_change.cooperative_observation import (
    bounds, context_measurement, correspondence, diagnose_requests, expand_intersecting_components, pattern_features,
    review_diagnosis,
)
from tests.test_stage08_change_verification import item


class SupplementTests(unittest.TestCase):
    def test_punctuation_is_not_discarded(self):
        image = np.full((30, 70, 3), 255, np.uint8)
        cv2.circle(image, (35, 18), 1, (0, 0, 0), -1)
        result = pattern_features("1.2", image)
        self.assertEqual(result["category"], "TEXT_CANDIDATE")
        self.assertTrue(result["physical_evidence_preserved"])

    def test_repeated_dots_need_geometric_support(self):
        image = np.full((20, 70, 3), 255, np.uint8)
        for x in (10, 20, 30, 40, 50):
            cv2.circle(image, (x, 10), 1, (0, 0, 0), -1)
        result = pattern_features(".....", image)
        self.assertEqual(result["category"], "GEOMETRIC_PATTERN_CANDIDATE")
        self.assertEqual(result["classification_status"], "HYPOTHESIS_NOT_VERIFIED")

    def test_differing_object_preserves_same_context_and_no_local_warp(self):
        ref = np.full((100, 100, 3), 255, np.uint8)
        cv2.rectangle(ref, (10, 10), (90, 90), (0, 0, 0), 2)
        cv2.line(ref, (45, 50), (55, 50), (0, 0, 0), 2)
        target = ref.copy()
        cv2.line(target, (45, 50), (55, 50), (255, 255, 255), 3)
        mask = np.ones((100, 100), bool)
        ctx = context_measurement(ref, target, mask, [35, 35, 65, 65], margin=30)
        self.assertGreaterEqual(ctx["symmetric_1px_ink_agreement"], .95)
        self.assertFalse(ctx["local_alignment_applied"])
        x = item()
        x["observations"]["correspondence"] = {
            "reference_id": "r", "target_id": "t", "status": "ONE_TO_ONE"}
        self.assertEqual(correspondence(x, ctx)["status"], "SAME_ENTITY_SUPPORTED")
        x["observations"]["correspondence"]["status"] = "AMBIGUOUS"
        self.assertEqual(correspondence(x, ctx)["status"], "AMBIGUOUS")

    def test_partial_coverage_cannot_support_identity(self):
        ref = np.zeros((60, 60, 3), np.uint8)
        mask = np.zeros((60, 60), bool)
        mask[:, :30] = True
        ctx = context_measurement(ref, ref, mask, [20, 20, 40, 40])
        x = item()
        x["observations"]["correspondence"] = {"status": "ONE_TO_ONE"}
        self.assertEqual(correspondence(x, ctx)["status"], "AMBIGUOUS")

    def test_both_missing_and_one_missing_route_without_mutation(self):
        r, t = item("r", "R_SUPPRESSED"), item("t", "T1")
        t["observations"]["text_relation"] = "UNMATCHED_REFERENCE_NOT_CONFIRMED_CHANGE"
        before = copy.deepcopy([r, t])
        selected, skipped = diagnose_requests([r, t], [], per_category=1)
        self.assertEqual({x["reason"] for x in selected},
                         {"ONE_SIDE_MISSING", "BOTH_OCR_UNOBSERVED_SMALL_RASTER"})
        self.assertEqual(skipped, [])
        self.assertEqual([r, t], before)
        self.assertEqual(selected, diagnose_requests([t, r], [], per_category=1)[0])

    def test_bounds_rejects_empty_and_clips(self):
        self.assertEqual(bounds([-5, 2, 8, 40], 20, 20), [0, 2, 8, 20])
        with self.assertRaises(ValueError):
            bounds([1, 1, 1, 2], 20, 20)

    def test_component_expansion_preserves_seed_and_frame(self):
        image = np.full((40, 40, 3), 255, np.uint8)
        cv2.rectangle(image, (9, 15), (15, 20), (0, 0, 0), -1)
        result = expand_intersecting_components(image, [12, 14, 14, 22], np.ones((40, 40), bool))
        self.assertEqual(result["seed_bbox_native"], [12, 14, 14, 22])
        self.assertEqual(result["bbox_native"], [9, 14, 16, 22])
        self.assertEqual(result["status"], "OBJECT_EXTENT_HYPOTHESIS_NOT_DETECTION")

    def test_reobservation_updates_review_reason_without_asserting_change(self):
        empty = {"status": "NOT_COMPARABLE"}
        reads = [{"role": "REFERENCE", "relation": "AGREES"},
                 {"role": "TARGET", "relation": "AGREES"}]
        self.assertEqual(review_diagnosis(reads, "2", "1", 0, empty), "TEXT_DIFFERENCE_SUPPORT_REVIEW")
        self.assertEqual(review_diagnosis(reads, "2", None, 0, empty), "INSUFFICIENT_EVIDENCE_REVIEW")
        reads.append({"role": "TARGET", "relation": "CONFLICTS"})
        self.assertEqual(review_diagnosis(reads, "2", "1", 0, empty), "OCR_CONFLICT_REVIEW")
        self.assertEqual(review_diagnosis([{"role": "TARGET", "relation": "NO_ORIGINAL"}],
                                          "2", None, 0, empty), "NEW_READING_REVIEW")
        physical = {"status": "COMPLETED", "counts": {"T2_A": {"added": 1, "removed": 0}}}
        self.assertEqual(review_diagnosis([], None, None, 0, physical), "PHYSICAL_RESIDUAL_REVIEW")


if __name__ == "__main__":
    unittest.main()
