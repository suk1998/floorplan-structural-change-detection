import json
import unittest

import cv2
import numpy as np
import pymupdf

from comparison_validation.circular_code_symbols.experiment_frame_exclusion import (
    RULE_PATH, combine, frame_masks, masked_ncc, rank_component,
)
from floorplan_change.space_symbol_library import _score
from floorplan_change.ui.pdf_loader import load_frame_bytes


class CircularFrameExclusionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.query = rng.random((32, 64))
        self.template = rng.random((32, 64))
        self.valid = np.ones((32, 64), bool)

    def test_all_valid_masks_reproduce_baseline_padding_and_search(self):
        result, diagnostics = masked_ncc(self.query, self.valid, self.template, self.valid)
        self.assertAlmostEqual(result["score"], _score(self.query, self.template, "TYPE"), places=6)
        self.assertTrue(np.all(diagnostics[:, 0] == 2048))
        self.assertEqual(diagnostics[24, 1], 2048)
        self.assertLess(diagnostics[0, 1], 2048)

    def test_every_shift_uses_identical_support_for_dot_and_both_energies(self):
        qmask, tmask = self.valid.copy(), self.valid.copy()
        qmask[:5, :20] = False
        tmask[25:, 40:] = False
        _, diagnostics = masked_ncc(self.query, qmask, self.template, tmask)
        q = np.pad(self.query, 3)
        valid = np.pad(qmask, 3, constant_values=True)
        for i in range(49):
            y, x = divmod(i, 7)
            common = valid[y:y+32, x:x+64] & tmask
            a, b = q[y:y+32, x:x+64][common], self.template[common]
            dot, qe, te = float(a @ b), float(a @ a), float(b @ b)
            self.assertEqual(diagnostics[i, 0], np.count_nonzero(common))
            np.testing.assert_allclose(diagnostics[i, 2:7],
                                       [a.sum(), b.sum(), qe, te, dot], rtol=1e-12)
            self.assertAlmostEqual(diagnostics[i, 7], dot/np.sqrt(qe*te), places=12)

    def test_excluded_ink_cannot_affect_the_common_support_score(self):
        query, template = self.query.copy(), self.query.copy()
        qmask, tmask = self.valid.copy(), self.valid.copy()
        qmask[:, :4] = False
        tmask[:, -4:] = False
        query[:, :4], template[:, -4:] = 999., 888.
        result, _ = masked_ncc(query, qmask, template, tmask)
        self.assertAlmostEqual(result["score"], 1.)
        self.assertEqual((result["shift_dx"], result["shift_dy"]), (0, 0))
        self.assertEqual(result["common_pixels"], 32*56)
        self.assertAlmostEqual(result["query_ink_sum"], self.query[:, 4:-4].sum())

    def test_no_support_or_energy_is_explicitly_unscored(self):
        for query, qmask, template, tmask in (
                (self.query, self.valid, self.template, ~self.valid),
                (self.query, ~self.valid, self.template, self.valid),
                (self.query*0, self.valid, self.template, self.valid),
                (self.query, self.valid, self.template*0, self.valid)):
            result, diagnostics = masked_ncc(query, qmask, template, tmask)
            self.assertIsNone(result["score"])
            self.assertEqual(result["status"], "NO_VALID_CORRELATION")
            self.assertTrue(np.isnan(diagnostics[:, 7]).all())
        tiny, _ = masked_ncc(self.query*1e-20, self.valid, self.query*1e-20, self.valid)
        self.assertAlmostEqual(tiny["score"], 1.)

    def test_unscored_samples_and_missing_components_are_preserved(self):
        samples = [{"sample_id": "good", "kind": "TYPE", "value": "WD",
                    "image": self.query, "valid": self.valid},
                   {"sample_id": "empty", "kind": "TYPE", "value": "PW",
                    "image": self.query, "valid": ~self.valid}]
        types, diagnostics = rank_component(self.query, self.valid, samples, "TYPE")
        self.assertEqual(types["value_rankings"][0]["value"], "WD")
        self.assertEqual(types["unscored_samples"][0]["sample_id"], "empty")
        self.assertEqual(len(diagnostics), 2)
        self.assertIsNone(types["margin"])
        baseline = {"ranked_code_candidates": [], "geometry": {"center_native": [1, 2]}}
        result = combine(baseline, types, {"value_rankings": [], "margin": None})
        self.assertEqual(result["status"], "NO_COMPLETE_COMPONENT_PAIR")
        self.assertEqual(result["reason_codes"], ["NO_VALID_NUMBER_CORRELATION"])
        self.assertIsNone(result["top1_code_candidate"])
        self.assertEqual(result["geometry"], baseline["geometry"])

    def test_min_combination_keeps_independent_result_ties_and_unknown_catalog_entries(self):
        def part(values):
            return {"value_rankings": [
                {"value": value, "score": score, "sample_id": value, "rank": i}
                for i, (value, score) in enumerate(values, 1)]}
        types = part([("WD", .9), ("PW", .8)])
        numbers = part([("5", .5), ("1", .4)])
        baseline = {"ranked_code_candidates": [
            {"code": family+"/"+number, "catalog_entry_iri": None,
             "catalog_status": "NOT_IN_EXISTING_INITIAL_GLOSSARY"}
            for family in ("WD", "PW") for number in ("1", "5")]}
        result = combine(baseline, types, numbers)
        self.assertEqual(result["independent_top1_components_code"], "WD/5")
        self.assertEqual(result["top1_code_candidate"], "PW/5")
        self.assertEqual(result["top_score_tied_codes"], ["PW/5", "WD/5"])
        self.assertEqual(result["code_matching_margin"], 0.)
        self.assertEqual(len(result["ranked_code_candidates"]), 4)
        self.assertTrue(all(c["catalog_entry_iri"] is None for c in result["ranked_code_candidates"]))

    def test_pdf_mask_keeps_original_grid_and_unrelated_interior_strokes(self):
        with pymupdf.open() as document:
            page = document.new_page(width=100, height=100)
            page.draw_circle((40, 40), 15, width=.6)
            page.draw_line((25, 40.06), (55, 40.06), width=.6)
            page.draw_line((45, 30), (45, 50), width=.3)
            data = document.tobytes()
        frame = load_frame_bytes(data, "test.pdf", "REFERENCE", 1, 2)
        with pymupdf.open(stream=data, filetype="pdf") as document:
            paths = document[0].get_drawings()
        circle = {"id": frame.frame_id+":pdf_path:0:closed_curve", "frame_id": frame.frame_id,
                  "coordinate_id": frame.native_coordinate.coordinate_id,
                  "bbox_native": [50., 50., 110., 110.], "center_native": [80., 80.]}
        segments = [(i, j, item, path) for i, path in enumerate(paths)
                    for j, item in enumerate(path["items"]) if item[0] == "l"]
        rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
        masks, meta = frame_masks(frame, circle, paths, segments, rule)
        self.assertEqual(meta["divider_path_index"], 1)
        np.testing.assert_array_equal(np.vstack((masks["upper"], masks["lower"])), masks["original"])
        self.assertTrue(masks["original"][14, 40])
        self.assertLess(frame.image[64, 90].min(), 255)
        self.assertTrue(masks["original"][0, 0])
        for half in ("upper", "lower"):
            expected = cv2.resize(masks[half].astype(np.uint8), (64, 32),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            np.testing.assert_array_equal(expected, masks[half+"_64x32"])


if __name__ == "__main__":
    unittest.main()
