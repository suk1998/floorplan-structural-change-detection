import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from comparison_validation.stage06_text_change.text_change import local_visual_masks
from floorplan_change.minimum_exit import (
    assess_physical, classify_blockers, review_regions, suppressed_hypothesis,
)
from floorplan_change.contracts import CoordinateFrame, CoordinateTransform
from comparison_validation.stage08_minimum_exit.run_experiment import observe, post_review


def fixture(algorithm="R_SUPPRESSED"):
    geo = {"status": "OBSERVED", "bbox": [4, 4, 12, 12]}
    item = {"evidence_id": "physical:1", "source_algorithm": algorithm,
            "source_observation_ids": ["original:1"], "comparability": "REVIEW",
            "comparison_geometry": geo, "reference_geometry": geo, "target_geometry": geo,
            "observations": {"before": None, "after": None}}
    reference = np.full((16, 16, 3), 255, dtype=np.uint8)
    target = reference.copy()
    target[5:11, 5:11] = 0
    counts = {name: {"added": int(a.sum()), "removed": int(b.sum())}
              for name, (a, b) in local_visual_masks(reference, target, np.ones((16, 16), bool)).items()}
    physical = {"source_evidence_id": "physical:1", "status": "COMPLETED", "counts": counts,
                "residual_pixels": sum(v["added"] + v["removed"] for v in counts.values()),
                "reference_crop": "ref.png", "target_crop": "target.png", "comparison_mask": "mask.npz"}
    review = {"method": "MANUAL_REFERENCE_TARGET_VISUAL_REVIEW", "reviewer": "test",
              "reason": "A black square is present only in the target.",
              "source_evidence_ids": ["physical:1"], "finding": "VISIBLE_CHANGE",
              "stable_spatial_correspondence": True, "artifacts_excluded": True,
              "candidate_change_verified": True, "reference_crop": "ref.png",
              "target_crop": "target.png", "comparison_mask": "mask.npz"}
    return item, physical, review


class MinimumExitTests(unittest.TestCase):
    def test_ocr_missing_or_conflicting_does_not_gate_physical_review(self):
        item, physical, review = fixture()
        for recognition in ("MISSING", "CONFLICT"):
            physical["recognition_status"] = recognition
            result = assess_physical(item, physical, review=review)
            self.assertEqual((result["status"], result["change_type"]), ("CONFIRMED", "UNKNOWN_CHANGE"))
            self.assertEqual(result["recognition_status"], recognition)
            self.assertEqual(result["object_identity"], "AMBIGUOUS")
            promoted = suppressed_hypothesis(item, result)
            self.assertEqual(promoted["source_evidence_ids"], ["physical:1"])
            self.assertEqual(promoted["source_observation_ids"], ["original:1"])

    def test_residual_and_incomplete_coverage_do_not_confirm(self):
        item, physical, review = fixture()
        self.assertGreater(physical["residual_pixels"], 0)
        result = assess_physical(item, physical)
        self.assertEqual(result["status"], "REVIEW")
        self.assertIsNone(suppressed_hypothesis(item, result))
        with self.assertRaises(ValueError):
            suppressed_hypothesis(item, {"status": "CONFIRMED"})
        physical["status"] = "NOT_COMPARABLE"
        self.assertEqual(assess_physical(item, physical, review=review)["status"], "NOT_COMPARABLE")

    def test_review_must_be_traceable_and_rule_out_artifacts(self):
        item, physical, review = fixture()
        for key in ("artifacts_excluded", "stable_spatial_correspondence", "candidate_change_verified"):
            bad = {**review, key: False}
            with self.assertRaises(ValueError):
                assess_physical(item, physical, review=bad)
        with self.assertRaises(ValueError):
            assess_physical(item, physical, review={**review, "reference_crop": "other.png"})

    def test_nearby_events_and_original_geometry_survive(self):
        item, physical, _ = fixture("R")
        second = copy.deepcopy(item)
        second["evidence_id"] = "physical:2"
        second["comparison_geometry"]["bbox"] = [5, 5, 13, 13]
        events = [{"event_id": "event:1", "source_evidence_ids": ["physical:1"],
                   "verification_status": "REVIEW", "reference_geometry": [item["reference_geometry"]],
                   "target_geometry": [item["target_geometry"]], "related_event_ids": ["event:2"]},
                  {"event_id": "event:2", "source_evidence_ids": ["physical:2"],
                   "verification_status": "REVIEW", "reference_geometry": [second["reference_geometry"]],
                   "target_geometry": [second["target_geometry"]], "related_event_ids": ["event:1"]}]
        before = copy.deepcopy((events, item, second))
        regions = review_regions(events, {"physical:1": item, "physical:2": second},
                                 {"physical:1": assess_physical(item, physical)})
        self.assertEqual([r["event_ids"] for r in regions], [["event:1"], ["event:2"]])
        self.assertEqual(regions[0]["related_event_ids_not_verified_duplicates"], ["event:2"])
        self.assertEqual((events, item, second), before)
        self.assertEqual(classify_blockers(events, {"physical:1": item, "physical:2": second})["total_events"], 2)
        physical["status"] = "NOT_COMPARABLE"
        regions = review_regions(events, {"physical:1": item, "physical:2": second},
                                 {"physical:1": assess_physical(item, physical)})
        self.assertEqual(regions[0]["display_status"], "REVIEW")
        self.assertEqual(regions[0]["current_physical_assessments"][0]["status"], "NOT_COMPARABLE")

    def test_existing_local_comparison_produces_trace_and_native_crops(self):
        item, _, _ = fixture()
        item["lineage"] = {"source_observation_ids": ["original:1"]}
        image = np.full((32, 32, 3), 255, dtype=np.uint8)
        changed = image.copy()
        changed[5:11, 5:11] = 0
        ref = SimpleNamespace(image=image, width=32, height=32)
        target = SimpleNamespace(image=changed, width=32, height=32)
        coord = CoordinateFrame("c", "frame", "NATIVE", 32, 32, "PIXEL", "edge")
        alignment = SimpleNamespace(
            target_to_reference=CoordinateTransform("identity", coord, coord, np.eye(3), "test"),
            comparable_mask=np.ones((32, 32), bool), aligned_reference=image)
        row = {"index": 1, "source_evidence_id": "physical:1", "category": "RASTER_SUPPRESSED"}
        with tempfile.TemporaryDirectory() as temp, patch(
                "comparison_validation.stage08_minimum_exit.run_experiment.OUT", Path(temp)):
            trace, result = observe(row, item, ref, target, alignment, [])
            self.assertEqual(trace["status"], "COMPLETED")
            self.assertEqual(result["status"], "REVIEW")
            self.assertTrue((Path(temp) / trace["comparison_mask"]).exists())
            self.assertTrue((Path(temp) / "sample_01_comparison.png").exists())

    def test_posthoc_counts_uint8_mask_pixels_not_intensity_sum(self):
        image = np.full((32, 32, 3), 255, dtype=np.uint8)
        frame = SimpleNamespace(image=image)
        retained = np.zeros((32, 32), np.uint8)
        retained[5:7, 5:7] = 255
        live = {"raw_added": retained > 0, "raw_removed": np.zeros_like(retained, bool)}
        raster = {"added_mask": retained, "removed_mask": np.zeros_like(retained)}
        case = {"gt_number": 1, "target_review_window": [4, 4, 12, 12],
                "reference_review_window": [4, 4, 12, 12],
                "target_review_window_fraction_in_requested_roi": 1.0}
        with tempfile.TemporaryDirectory() as temp, patch(
                "comparison_validation.stage08_minimum_exit.run_experiment.OUT", Path(temp)), patch(
                "comparison_validation.stage08_minimum_exit.run_experiment.read", return_value={"cases": [case]}):
            result = post_review(frame, frame, [], {}, live, raster)
            self.assertEqual(result[0]["raster_retained_pixels_in_window"], 4)
            self.assertEqual(result[0]["raster_raw_pixels_in_window"], 4)


if __name__ == "__main__":
    unittest.main()
