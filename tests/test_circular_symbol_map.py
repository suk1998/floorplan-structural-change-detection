from copy import deepcopy
import math
import unittest

from comparison_validation.circular_code_symbols.build_symbol_maps import evaluate_map
from floorplan_change.circular_symbol_map import MIN_CODE_SIMILARITY, build_circular_symbol_map


def component(values):
    return {
        "value_rankings": [{"value": value, "score": score, "sample_id": value, "rank": rank}
                           for rank, (value, score) in enumerate(values, 1)],
        "margin": values[0][1]-values[1][1] if len(values) > 1 else None,
    }


def documents(score=.8):
    frame = {"frame_id": "f1", "native_coordinate_id": "f1:native"}
    match = {
        "symbol_observation_id": "f1:circle:1", "frame_id": "f1", "coordinate_id": "f1:native",
        "source_observation": {"id": "f1:circle:1", "frame_id": "f1", "coordinate_id": "f1:native"},
        "geometry": {"center_native": [30., 40.], "radius_native_px": 10.,
                     "pdf_page": {"center": [15., 20.], "radius_points": 5.}},
        "type_matching": component([("SD", .9), ("PD", .85)]),
        "number_matching": component([("1", score), ("2", .4)]),
        "ranked_code_candidates": [{"code": "PD/1", "score": score}, {"code": "SD/1", "score": score}],
        "top1_code_candidate": "PD/1", "top_score_tied_codes": ["PD/1", "SD/1"],
        "independent_top1_components_code": "SD/1", "code_matching_margin": 0.,
        "exact_library_source_observation": False, "grounded_opening_id": None,
    }
    full = {"frame": frame, "library_digest": "library", "normalization": {"size_wh": [64, 32]},
            "shares_library_source_pdf_page": False, "method": "FULL", "matches": [match]}
    excluded = {**deepcopy(full), "method": "EXCLUDED", "experiment_rule_sha256": "fixed-rule"}
    return full, excluded


class CircularSymbolMapTests(unittest.TestCase):
    def test_exact_threshold_below_and_missing_presence_preserve_observations(self):
        for score, expected in ((MIN_CODE_SIMILARITY, "REVIEW_CANDIDATE"),
                                (math.nextafter(MIN_CODE_SIMILARITY, 0), "BELOW_THRESHOLD"),
                                (None, "NO_CANDIDATE")):
            with self.subTest(score=score):
                full, excluded = documents()
                full["matches"][0]["ranked_code_candidates"] = (
                    [{"code": "PD/1", "score": score}] if score is not None else [])
                symbol = build_circular_symbol_map(full, excluded)["symbols"][0]
                self.assertEqual(symbol["status"], expected)
                self.assertEqual(symbol["presence"]["full_frame_code_similarity"], score)
                self.assertEqual(symbol["identification"]["primary"]["code"], "SD/1")
                self.assertEqual(symbol["code_candidate"], "SD/1" if expected == "REVIEW_CANDIDATE" else None)

    def test_independent_labels_ignore_min_first_and_keep_raw_geometry_and_scores(self):
        full, excluded = documents()
        excluded["matches"][0]["type_matching"] = component([("WD", .9), ("SD", .8)])
        before = deepcopy((full, excluded))
        symbol = build_circular_symbol_map(full, excluded)["symbols"][0]
        self.assertEqual(symbol["code_candidate"], "WD/1")
        self.assertEqual(symbol["identification"]["secondary"]["code"], "SD/1")
        self.assertEqual(symbol["agreement"], {"type": "DISAGREE", "number": "AGREE"})
        self.assertEqual(symbol["matching_observations"]["full_frame"], full["matches"][0])
        self.assertEqual(symbol["location"]["pdf_page"], full["matches"][0]["geometry"]["pdf_page"])
        self.assertIsNone(symbol["grounded_opening_id"])
        self.assertEqual((full, excluded), before)
        symbol["matching_observations"]["full_frame"]["geometry"]["center_native"][0] = 999
        self.assertEqual((full, excluded), before)

    def test_component_ties_are_not_lexically_forced_but_min_ties_do_not_block(self):
        full, excluded = documents()
        self.assertEqual(build_circular_symbol_map(full, excluded)["symbols"][0]["code_candidate"], "SD/1")
        excluded["matches"][0]["type_matching"] = component([("SD", .9), ("WD", .9)])
        symbol = build_circular_symbol_map(full, excluded)["symbols"][0]
        self.assertEqual(symbol["status"], "REVIEW_CANDIDATE")
        self.assertIsNone(symbol["code_candidate"])
        self.assertEqual(symbol["identification"]["primary"]["top_code_options"], ["SD/1", "WD/1"])
        self.assertEqual(symbol["agreement"]["type"], "COMPONENT_TIE")
        excluded["matches"][0]["type_matching"] = component([("SD", .9), ("WD", math.nextafter(.9, 0))])
        self.assertEqual(build_circular_symbol_map(full, excluded)["symbols"][0]["code_candidate"], "SD/1")

    def test_missing_primary_does_not_fall_back_to_secondary(self):
        full, excluded = documents()
        excluded["matches"][0]["number_matching"] = component([])
        symbol = build_circular_symbol_map(full, excluded)["symbols"][0]
        self.assertIsNone(symbol["code_candidate"])
        self.assertEqual(symbol["identification"]["primary"]["status"], "NO_COMPLETE_COMPONENT_PAIR")
        self.assertEqual(symbol["identification"]["secondary"]["code"], "SD/1")
        self.assertEqual(symbol["agreement"]["number"], "NO_COMPARABLE_CANDIDATE")

    def test_incompatible_inputs_and_invalid_scores_fail_explicitly(self):
        for field in ("library_digest", "frame", "normalization"):
            full, excluded = documents()
            excluded[field] = "other"
            with self.assertRaisesRegex(ValueError, "disagree"):
                build_circular_symbol_map(full, excluded)
        for scenario in ("missing", "duplicate", "geometry", "coordinates", "nan"):
            full, excluded = documents()
            if scenario == "missing":
                excluded["matches"] = []
            elif scenario == "duplicate":
                excluded["matches"].append(deepcopy(excluded["matches"][0]))
            elif scenario == "geometry":
                excluded["matches"][0]["geometry"]["radius_native_px"] = 20.
            elif scenario == "coordinates":
                for result in (full, excluded):
                    result["matches"][0]["coordinate_id"] = "another-frame:native"
            else:
                excluded["matches"][0]["type_matching"]["value_rankings"][0]["score"] = float("nan")
            with self.subTest(scenario=scenario), self.assertRaises(ValueError):
                build_circular_symbol_map(full, excluded)

    def test_presence_confusion_and_identification_failure_are_separate(self):
        symbols, reviews = [], {}
        for index, (is_code, eligible) in enumerate(((True, True), (True, False),
                                                    (False, True), (False, False))):
            full, excluded = documents(.8 if eligible else .6)
            for result in (full, excluded):
                match = result["matches"][0]
                match["symbol_observation_id"] = str(index)
                match["source_observation"]["id"] = str(index)
            symbol = build_circular_symbol_map(full, excluded)["symbols"][0]
            symbols.append(symbol)
            reviews[str(index)] = {"review_group": "CODE" if is_code else "NO_VISIBLE_CODE",
                                   "expected_type": "WD" if is_code else None,
                                   "expected_number": "1" if is_code else None}
        result = evaluate_map({"symbols": symbols}, reviews)
        for key in ("true_positive", "false_positive", "true_negative", "false_negative"):
            self.assertEqual(result["counts"][key], 1)
        self.assertEqual(result["presence_precision"], .5)
        self.assertEqual(result["presence_recall_on_detected_observations"], .5)
        self.assertEqual(result["counts"]["primary_code_correct_all_reviewed_codes"], 0)
        self.assertEqual(len(result["identification_failures"]), 2)
        with self.assertRaisesRegex(ValueError, "cover every"):
            evaluate_map({"symbols": symbols}, {})


if __name__ == "__main__":
    unittest.main()
