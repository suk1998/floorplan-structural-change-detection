from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from comparison_validation.circular_code_symbols.evaluate_drawings import _comparison, _review_by_path, _summary


class CircularHeldOutEvaluationTests(unittest.TestCase):
    def test_reference_coverage_rejects_missing_extra_and_duplicate_observations(self):
        labels = {"codes": [[1, "WD", "1"]], "other_annotation_path_indices": [2],
                  "no_visible_code_path_indices": [3]}
        self.assertEqual(_review_by_path(labels, {1, 2, 3})[2]["review_group"], "OTHER_ANNOTATION")
        for observed in ({1, 2}, {1, 2, 3, 4}):
            with self.assertRaises(ValueError):
                _review_by_path(labels, observed)
        labels["no_visible_code_path_indices"].append(1)
        with self.assertRaises(ValueError):
            _review_by_path(labels, {1, 2, 3})

    def test_correct_lexical_first_is_not_unique_identification(self):
        row = self.row("CODE", 1, 3, True)
        result = _summary([row])
        self.assertEqual(result["code_first_correct"], 1)
        self.assertEqual(result["code_unique_top1_correct"], 0)
        self.assertEqual(result["code_correct_first_but_tied"], 1)
        self.assertEqual(result["component_pair_correct"], 1)

    def test_truth_in_tie_is_distinct_from_wrong_components(self):
        tied = self.row("CODE", 2, 2, True)
        wrong = self.row("CODE", 4, 1, False)
        wrong["expected_number_rank"] = 3
        result = _summary([tied, wrong])
        self.assertEqual(result["code_truth_in_top_tie"], 1)
        self.assertEqual(result["code_first_wrong"], 2)
        self.assertEqual(result["code_unique_top1_correct"], 0)
        self.assertEqual(result["component_pair_correct"], 1)

    def test_missing_scores_and_noncodes_remain_counted_without_invented_scores(self):
        code = self.row("CODE", None, 0, False)
        noncode = self.row("NO_VISIBLE_CODE", None, 0, False)
        for row in (code, noncode):
            row["candidate_status"] = "NO_COMPLETE_COMPONENT_PAIR"
            for metric in ("type_similarity", "number_similarity", "code_similarity",
                           "type_margin", "number_margin", "code_margin"):
                row[metric] = None
        result = _summary([code, noncode])
        self.assertEqual((result["observations"], result["reviewed_codes"], result["reviewed_noncodes"]),
                         (2, 1, 1))
        self.assertEqual(result["no_complete_pair"], 2)
        self.assertIsNone(result["distributions"]["code_similarity"]["codes"]["min"])
        self.assertIsNone(result["distributions"]["code_similarity"]["range_overlap"])

    def test_missing_component_candidates_do_not_drop_failure_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "crops").mkdir()
            crop = np.full((20, 20, 3), 255, np.uint8)
            for name in ("1-original.png", "1-upper.png"):
                self.assertTrue(cv2.imwrite(str(folder / "crops" / name), crop))
            result = _comparison(
                folder, {"number_matching": {"value_rankings": []}},
                {"path_index": 1, "expected_number": "1"}, "number", {}, folder / "comparison.png")
            self.assertIsNone(result["top1"])
            self.assertIsNone(result["correct_value_candidate"])
            self.assertTrue((folder / "comparison.png").is_file())

    @staticmethod
    def row(group, rank, ties, in_tie):
        return {
            "review_group": group, "expected_type_rank": 1, "expected_number_rank": 1,
            "expected_code_rank": rank, "code_ties": ties, "truth_in_top_tie": in_tie,
            "candidate_status": "RANKED_UNCLASSIFIED",
            "type_similarity": .8, "number_similarity": .7, "code_similarity": .7,
            "type_margin": .1, "number_margin": .1, "code_margin": 0. if ties > 1 else .1,
        }


if __name__ == "__main__":
    unittest.main()
