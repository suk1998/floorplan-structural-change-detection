import unittest

import numpy as np

from comparison_validation.stage06_text_change.task06_2 import (
    classify_glm_output, evidence_relation, select_reobservation,
)
from comparison_validation.stage06_text_change.build_task06_2 import crop_pair_comparisons, local_pixel_evidence


def obj(identifier, text, status="COMPARABLE_REVIEW"):
    return {"object_id": identifier, "comparison_status": status,
            "recognition_alternatives": [{"raw_text": text}]}


class Task062SelectionTest(unittest.TestCase):
    def test_all_unmatched_and_cross_type_objects_selected(self):
        objects = [obj("r", "WD"), obj("t", "2"), obj("u", "unmatched"),
                   obj("outside", "", "NOT_COMPARABLE")]
        decisions = {d["object_id"]: d for d in select_reobservation(
            objects, [{"reference_id": "r", "target_id": "t"}])}
        self.assertEqual(decisions["r"]["selection_status"], "SELECTED")
        self.assertEqual(decisions["t"]["selection_status"], "SELECTED")
        self.assertEqual(decisions["u"]["selection_status"], "SELECTED")
        self.assertEqual(decisions["r"]["opposite_object_ids"], ["t"])
        self.assertEqual(decisions["outside"]["selection_status"], "REOBSERVATION_NOT_COMPARABLE")

    def test_unchanged_unambiguous_pair_needs_no_reobservation(self):
        decisions = select_reobservation([obj("r", "123"), obj("t", "123")],
                                        [{"reference_id": "r", "target_id": "t"}])
        self.assertTrue(all(d["selection_status"] == "NO_REOBSERVATION_NEEDED" for d in decisions))

    def test_glm_bad_outputs_retained_but_not_accepted(self):
        self.assertEqual(classify_glm_output("```markdown\n\n```", "EOS"), "INVALID_EMPTY_MARKDOWN")
        self.assertEqual(classify_glm_output("= " * 20, "EOS"), "INVALID_REPETITION")
        self.assertEqual(classify_glm_output("2", "TRUNCATED_TOKEN_LIMIT"), "INVALID_INCOMPLETE_GENERATION")
        self.assertEqual(classify_glm_output('{"text":"1"}', "EOS"), "UNVERIFIED_STRUCTURED_OUTPUT")
        self.assertEqual(classify_glm_output("The image contains a number.", "EOS"), "UNVERIFIED_EXPLANATION")
        self.assertEqual(classify_glm_output("WD/2", "EOS"), "OUTPUT_UNVERIFIED")

    def test_conflict_requires_positive_sameness_not_missing_t2(self):
        self.assertEqual(evidence_relation(comparable=True, ocr_difference=True, t2_positive=False,
                                           exact_same_pixels=False, correspondence_unique=True), "OCR_ONLY")
        self.assertEqual(evidence_relation(comparable=True, ocr_difference=True, t2_positive=False,
                                           exact_same_pixels=True, correspondence_unique=True), "CONFLICT")
        self.assertEqual(evidence_relation(comparable=False, ocr_difference=True, t2_positive=False,
                                           exact_same_pixels=False, correspondence_unique=True), "NOT_COMPARABLE")

    def test_opposite_crop_difference_is_preserved_without_new_detection(self):
        readings = [{"sample_kind": "SOURCE_CROSS", "sample_id": "s", "recognizer_id": "ppocrv5", "raw_text": "2"},
                    {"sample_kind": "OPPOSITE_REOBSERVATION", "sample_id": "t", "recognizer_id": "ppocrv5", "raw_text": "1"}]
        pairs = crop_pair_comparisons(readings)
        self.assertEqual(pairs[0]["status"], "DIFFERENT_CROP_OUTPUT_REVIEW")
        self.assertEqual(pairs[0]["source_sample_id"], "s")
        self.assertEqual(pairs[0]["opposite_sample_id"], "t")

    def test_exact_pixel_comparison_requires_valid_comparison_mask(self):
        image = np.full((8, 8, 3), 255, dtype=np.uint8)
        mask = np.ones((8, 8), dtype=bool)
        box = [1, 1, 5, 5]
        self.assertTrue(local_pixel_evidence(image, image.copy(), mask, box, box)["exact_same_pixels"])
        changed = image.copy()
        changed[2, 2] = 0
        self.assertEqual(local_pixel_evidence(image, changed, mask, box, box)["different_rgb_pixel_count"], 1)
        mask[2, 2] = False
        self.assertEqual(local_pixel_evidence(image, changed, mask, box, box)["status"], "NOT_COMPARABLE")


if __name__ == "__main__":
    unittest.main()
