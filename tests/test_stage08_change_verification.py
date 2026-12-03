import copy
import unittest
from types import SimpleNamespace

from floorplan_change.change_verification import (
    assess_change, assess_sameness, consolidate, integrity_check, select_reobservations, verify_events,
)
from tests.test_stage07_evidence_fusion import evidence


def item(identifier="a", algorithm="T1"):
    value = evidence(identifier, algorithm, [1, 1, 5, 5])
    value["lineage"] = {"reference_source_sha256": "r", "target_source_sha256": "t",
                        "source_observation_ids": value["source_observation_ids"]}
    return value


def event(identifier, source):
    return {"event_id": identifier, "source_evidence_ids": [source], "reference_geometry": [],
            "target_geometry": [], "related_event_ids": []}


class VerificationTests(unittest.TestCase):
    def test_changed_text_and_one_to_one_are_not_automatically_same_entity(self):
        x = item()
        x["observations"] = {"before": "1", "after": "2",
                             "correspondence": {"reference_id": "r", "target_id": "t",
                                                "status": "ONE_TO_ONE"}}
        s = assess_sameness(x)
        self.assertEqual(s["status"], "AMBIGUOUS")
        self.assertEqual(assess_change(x, s)["status"], "REVIEW")

    def test_repeated_string_at_other_location_does_not_establish_identity(self):
        x = item()
        x["observations"] = {"before": "2", "after": "2",
                             "text_relation": "UNMATCHED_REFERENCE_NOT_CONFIRMED_CHANGE"}
        self.assertEqual(assess_sameness(x)["status"], "UNMATCHED")

    def test_small_and_single_physical_evidence_survive_failed_reobservation(self):
        x = item("small", "R_SUPPRESSED")
        selected, rest = select_reobservations([x], per_category=1)
        self.assertEqual(selected[0]["evidence_id"], "small")
        self.assertEqual(rest, [])
        result = assess_change(x, assess_sameness(x), {"status": "FAILED"})
        self.assertEqual(result["status"], "REVIEW")
        self.assertIn("SMALL_RASTER_REGION_PRESERVED", result["reason_codes"])
        self.assertIn("REOBSERVATION_FAILED", result["reason_codes"])

    def test_local_residual_and_zero_are_not_proof(self):
        x = item("physical", "R")
        s = assess_sameness(x)
        for pixels in (0, 100):
            self.assertEqual(assess_change(x, s, {"status": "COMPLETED", "residual_pixels": pixels})["status"],
                             "REVIEW")

    def test_existing_crop_rerecognition_informs_but_never_overrides_original(self):
        x = item()
        x["observations"] = {"before": "1", "after": "2"}
        context = [{"evidence_id": "crop", "input_role": "REFERENCE_ALIGNED",
                    "raw_text": "7", "engine": "ppocrv6"}]
        result = assess_change(x, assess_sameness(x), recognition_context=context)
        self.assertIn("CROP_RECOGNITION_CONFLICTS_NOT_GROUND_TRUTH", result["reason_codes"])
        self.assertEqual(result["status"], "REVIEW")
        self.assertEqual(x["observations"]["before"], "1")

    def test_positive_review_distinguishes_change_from_representation(self):
        x = item()
        review = {"method": "MANUAL_REFERENCE_TARGET_VISUAL_REVIEW", "reviewer": "reviewer",
                  "reason": "compared original crops", "source_evidence_ids": ["a"],
                  "entity_status": "SAME_ENTITY_SUPPORTED", "finding": "VISIBLE_CHANGE",
                  "candidate_change_verified": True}
        s = assess_sameness(x, review)
        self.assertEqual(assess_change(x, s, review=review)["status"], "CONFIRMED")
        review["finding"] = "SAME_OBSERVED_ATTRIBUTE"
        review["observed_attribute"] = "visible structure"
        review["attribute_matches_candidate"] = True
        review["comparison_complete"] = True
        self.assertEqual(assess_change(x, s, review=review)["status"], "EXCLUDED")
        review["entity_status"] = "AMBIGUOUS"
        with self.assertRaisesRegex(ValueError, "same-entity"):
            assess_change(x, assess_sameness(x, review), review=review)

    def test_missing_review_provenance_cannot_exclude(self):
        x = item()
        with self.assertRaisesRegex(ValueError, "traceable"):
            assess_change(x, assess_sameness(x), review={"finding": "SAME_OBSERVED_ATTRIBUTE"})

    def test_conflicting_verified_decisions_are_not_silently_excluded(self):
        ev = event("event", "a")
        ev["source_evidence_ids"].append("b")
        assessments = {"a": {"status": "CONFIRMED", "reason_codes": ["VISIBLE_CHANGE"]},
                       "b": {"status": "EXCLUDED", "reason_codes": ["SAME_ATTRIBUTE"]}}
        self.assertEqual(verify_events([ev], assessments)[0]["verification_status"], "REVIEW")
        assessments["b"]["status"] = "REVIEW"
        self.assertEqual(verify_events([ev], assessments)[0]["verification_status"], "CONFIRMED")

    def test_not_comparable_is_not_no_change(self):
        x = item()
        x["comparability"] = "NOT_COMPARABLE"
        self.assertEqual(assess_change(x, assess_sameness(x))["status"], "NOT_COMPARABLE")

    def test_exact_duplicate_pair_merges_without_transitive_spatial_merge(self):
        a, b, c = item("a"), item("b"), item("c")
        for x, target in ((a, "t1"), (b, "t1"), (c, "t2")):
            x["observations"] = {"before": "12", "after": "13",
                                 "correspondence": {"reference_id": "r", "target_id": target,
                                                    "status": "AMBIGUOUS"}}
        events = [event("e1", "a"), event("e2", "b"), event("e3", "c")]
        before = copy.deepcopy(events)
        combined, mapping = consolidate(events, {x["evidence_id"]: x for x in (a, b, c)})
        self.assertEqual(events, before)
        self.assertEqual(len(combined), 2)
        self.assertEqual(mapping["e1"], mapping["e2"])
        self.assertNotEqual(mapping["e2"], mapping["e3"])
        self.assertEqual(next(x for x in combined if x["event_id"] == mapping["e1"])["source_evidence_ids"],
                         ["a", "b"])
        self.assertEqual(combined, consolidate(list(reversed(events)),
                                                {x["evidence_id"]: x for x in (a, b, c)})[0])

    def test_integrity_rejects_foreign_or_generated_ocr(self):
        x = item("a", "R")
        ref = SimpleNamespace(frame_id="ref", source_sha256="r")
        target = SimpleNamespace(frame_id="target", source_sha256="t")
        self.assertEqual(list(integrity_check([x], [event("e", "a")], reference=ref, target=target,
                                              transform_id="r2t")), ["a"])
        x["observations"]["source_engines"] = ["GLM-OCR"]
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            integrity_check([x], [event("e", "a")], reference=ref, target=target, transform_id="r2t")

    def test_integrity_rejects_unlinked_derived_ocr(self):
        x = item()
        ref = SimpleNamespace(frame_id="ref", source_sha256="r")
        target = SimpleNamespace(frame_id="target", source_sha256="t")
        with self.assertRaisesRegex(ValueError, "Unknown OCR source lineage"):
            integrity_check([x], [event("e", "a")], reference=ref, target=target, transform_id="r2t")

    def test_selection_is_balanced_and_deterministic(self):
        xs = [item("b", "R_SUPPRESSED"), item("a", "R_SUPPRESSED")]
        xs.append(item("c"))
        xs[-1]["observations"]["correspondence"] = {"status": "AMBIGUOUS"}
        first = select_reobservations(xs, per_category=1)
        self.assertEqual(first, select_reobservations(list(reversed(xs)), per_category=1))
        self.assertEqual({x["evidence_id"] for x in first[0]}, {"a", "c"})
        self.assertEqual(first[1][0]["status"], "NOT_PROCESSED_LIMIT")


if __name__ == "__main__":
    unittest.main()
