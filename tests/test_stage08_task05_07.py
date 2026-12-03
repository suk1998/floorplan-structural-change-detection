import copy
import unittest
from unittest.mock import patch

import numpy as np

from comparison_validation.stage08_supplement_2.run_experiment import CONFIG, select
from floorplan_change.cooperative_reconstruction import (
    consolidate_verified, physical_change_support, reconstruct, verify_change,
)
from tests.test_stage08_change_verification import item


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.seed = {"evidence_id": "seed", "comparison_bbox": [1, 1, 9, 9],
                     "previous_status": "UNMATCHED", "observed_seed": True}
        self.reads = [{"observation_id": "r", "role": "REFERENCE", "status": "COMPLETED", "raw_text": "2"},
                      {"observation_id": "t", "role": "TARGET", "status": "COMPLETED", "raw_text": "1"}]
        self.context = {"status": "OBSERVED", "context_coverage_fraction": 1.,
                        "reference_ink_pixels": 80, "target_ink_pixels": 80,
                        "symmetric_1px_ink_agreement": 1.}

    def test_projected_reading_reconstructs_but_does_not_invent_detection(self):
        result = reconstruct(self.seed, self.reads, [], self.context, coverage_complete=True)
        self.assertEqual(result["status"], "AMBIGUOUS")
        self.assertEqual(result["previous_status"], "UNMATCHED")
        self.assertEqual(result["reading_ids"], ["r", "t"])
        self.assertTrue(result["recognition_crop_is_not_detection"])

    def test_competing_and_partial_coverage_do_not_support_identity(self):
        candidate = {"observation_id": "x", "comparison_bbox": [1, 1, 9, 9],
                     "geometry_status": "OBSERVED", "reading_supports_candidate": True}
        result = reconstruct(self.seed, self.reads, [candidate], self.context, coverage_complete=True)
        self.assertEqual(result["status"], "SAME_ENTITY_SUPPORTED")
        competitor = {**candidate, "observation_id": "y"}
        self.assertEqual(reconstruct(self.seed, self.reads, [candidate, competitor], self.context,
                                     coverage_complete=True)["status"], "AMBIGUOUS")
        reverse = {**self.seed, "reverse_competitor_ids": ["other"]}
        self.assertEqual(reconstruct(reverse, self.reads, [candidate], self.context,
                                     coverage_complete=True)["status"], "AMBIGUOUS")
        self.assertEqual(reconstruct(self.seed, self.reads, [candidate], self.context,
                                     coverage_complete=False)["status"], "NOT_COMPARABLE")

    def test_cooperative_verification_and_unchanged_attribute(self):
        same = {"status": "SAME_ENTITY_SUPPORTED"}
        phys = {"coverage_complete": True, "localized_change_supported": True}
        self.assertEqual(verify_change(same, "2", "1", phys)["status"], "CONFIRMED")
        self.assertEqual(verify_change({"status": "AMBIGUOUS"}, "2", "1", phys)["status"], "REVIEW")
        self.assertEqual(verify_change(same, "2", "1", {**phys, "recognition_conflict": True})["status"], "REVIEW")
        equal = {**phys, "exact_visible_equality": True, "attribute_complete": True}
        self.assertEqual(verify_change(same, "2", "2", equal)["status"], "EXCLUDED")
        self.assertEqual(verify_change(same, "2", "2", {**equal, "attribute_complete": False})["status"], "REVIEW")
        self.assertEqual(verify_change(same, "2", "1", {**phys, "coverage_complete": False})["status"],
                         "NOT_COMPARABLE")

    def test_local_physical_support_requires_both_directions_and_observed_unit(self):
        counts = {"T2_A": {"added": 4, "removed": 3}}
        physical = physical_change_support(True, counts, same_observed_region=True)
        self.assertTrue(physical["localized_change_supported"])
        self.assertFalse(physical_change_support(True, counts, same_observed_region=False)["localized_change_supported"])
        self.assertFalse(physical_change_support(True, {"T2_A": {"added": 4, "removed": 0}},
                                                 same_observed_region=True)["localized_change_supported"])
        self.assertEqual(verify_change({"status": "SAME_ENTITY_SUPPORTED"}, "2", "1", physical)["status"],
                         "CONFIRMED")

    def test_verified_same_unit_only_nontransitive_and_preserves_input(self):
        proof = {"verified": True, "reference_observation_id": "r", "target_observation_id": "t",
                 "attribute": "text", "physical_change_id": "mask1"}
        events = [{"event_id": "e1", "source_evidence_ids": ["t1"], "verification_status": "CONFIRMED",
                   "same_unit_proof": proof},
                  {"event_id": "e2", "source_evidence_ids": ["t2"], "verification_status": "CONFIRMED",
                   "same_unit_proof": proof},
                  {"event_id": "e3", "source_evidence_ids": ["nearby"], "verification_status": "CONFIRMED",
                   "same_unit_proof": {**proof, "physical_change_id": "mask2"}}]
        original = copy.deepcopy(events)
        result = consolidate_verified(events)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["source_evidence_ids"], ["t1", "t2"])
        self.assertEqual(events, original)
        self.assertEqual(result, consolidate_verified(list(reversed(events))))

    def test_request_budget_deduplicates_space_and_terminates(self):
        first, overlap, distant = item("a"), item("b"), item("c")
        for value in (first, overlap, distant):
            value["observations"]["text_relation"] = "UNMATCHED_REFERENCE"
        distant["comparison_geometry"]["bbox"] = [20, 20, 24, 24]
        with patch.dict(CONFIG, {"per_category": 2, "total_candidates": 2}):
            chosen, skipped = select([overlap, distant, first], np.ones((30, 30), dtype=bool))
        self.assertEqual({row["source_evidence_id"] for row in chosen}, {"a", "c"})
        self.assertEqual(skipped[0]["reason"], "SPATIAL_REQUEST_DUPLICATE")


if __name__ == "__main__":
    unittest.main()
