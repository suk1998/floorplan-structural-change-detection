from copy import deepcopy
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from floorplan_change.circular_symbol_library import build_library, load_library, match_circular_symbols
from floorplan_change.contracts import DrawingFrame
from floorplan_change.public_symbol_library import normalize_for_publication, prepare_public_library
from comparison_validation.circular_code_symbols.experiment_frame_exclusion import rank_component


def inventory(frame, boxes):
    return {
        "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
        "source_sha256": frame.source_sha256, "role": frame.role,
        "page_index": frame.page_index, "render_scale": frame.render_scale,
        "circles": [
            {"id": f"{frame.frame_id}:pdf_path:{index}:closed_curve", "frame_id": frame.frame_id,
             "coordinate_id": frame.native_coordinate.coordinate_id, "bbox_native": box,
             "center_native": [(box[0]+box[2])/2, (box[1]+box[3])/2]}
            for index, box in boxes
        ],
    }


class CircularSymbolLibraryTests(unittest.TestCase):
    def setUp(self):
        image = np.full((130, 130, 3), 255, np.uint8)
        boxes = []
        annotations = []
        for index, (cx, cy, family, number) in enumerate(
                ((30, 30, "WD", "1"), (90, 30, "WD", "1"), (30, 90, "PW", "5"))):
            cv2.circle(image, (cx, cy), 20, (0, 0, 0), 1)
            cv2.line(image, (cx-20, cy), (cx+20, cy), (0, 0, 0), 1)
            cv2.putText(image, number, (cx-5, cy-4), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
            cv2.putText(image, family, (cx-14, cy+13), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
            boxes.append((index, [cx-20, cy-20, cx+20, cy+20]))
            annotations.append({"path_index": index, "lower_type": family, "upper_number": number})
        self.seed = DrawingFrame("seed", "REFERENCE", "IMAGE", "seed-hash",
                                 None, 130, 130, None, 0, image)
        self.inventory = inventory(self.seed, boxes)
        self.review = {"source_frame_id": "seed", "opening_code_samples": annotations}
        self.library = build_library(self.seed, self.inventory, self.review)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "library.json"
        self.path.write_text(json.dumps(self.library), encoding="utf-8")

    def test_components_recombine_independently_and_unknown_catalog_codes_are_not_filtered(self):
        self.assertEqual(len(self.library["samples"]), 6)
        self.assertEqual(sum(s["source"]["reviewed_code"] == "WD/1" for s in self.library["samples"]), 4)
        for role in ("REFERENCE", "TARGET"):
            with self.subTest(role=role):
                image = np.full_like(self.seed.image, 255)
                image[10:30, 10:50] = self.seed.image[70:90, 10:50]
                image[30:50, 10:50] = self.seed.image[30:50, 10:50]
                query = DrawingFrame(role.lower(), role, "IMAGE", role+"-hash",
                                     None, 130, 130, None, 0, image)
                own_inventory = inventory(query, [(0, [10, 10, 50, 50])])
                before = deepcopy(own_inventory)
                result = match_circular_symbols(query, own_inventory, self.path)
                match = result["matches"][0]
                self.assertEqual(match["type_matching"]["value_rankings"][0]["value"], "WD")
                self.assertEqual(match["number_matching"]["value_rankings"][0]["value"], "5")
                self.assertEqual(match["top1_code_candidate"], "WD/5")
                self.assertEqual(len(match["ranked_code_candidates"]), 4)
                self.assertIsNone(match["ranked_code_candidates"][0]["catalog_entry_iri"])
                self.assertEqual(match["ranked_code_candidates"][0]["catalog_status"],
                                 "NOT_IN_EXISTING_INITIAL_GLOSSARY")
                self.assertEqual(len(match["type_matching"]["sample_rankings"]), 3)
                self.assertEqual(len(match["number_matching"]["sample_rankings"]), 3)
                self.assertEqual(match["geometry"]["center_native"], [30, 30])
                self.assertFalse(match["exact_library_source_observation"])
                self.assertIsNone(result["threshold"])
                self.assertEqual(result["code_presence_classification"], "NOT_PERFORMED")
                self.assertIsNone(match["grounded_opening_id"])
                self.assertEqual(own_inventory, before)
                own_inventory["circles"][0]["code_candidates"] = [{"code": "FSD/1", "score": 1.}]
                changed_metadata = match_circular_symbols(query, own_inventory, self.path)
                self.assertEqual(changed_metadata["matches"][0]["ranked_code_candidates"],
                                 match["ranked_code_candidates"])

    def test_blank_and_partial_observations_are_retained_without_invented_scores(self):
        image = np.full_like(self.seed.image, 255)
        image[30:50, 10:50] = self.seed.image[30:50, 10:50]
        query = DrawingFrame("blank-query", "TARGET", "IMAGE", "blank-hash",
                             None, 130, 130, None, 0, image)
        result = match_circular_symbols(
            query, inventory(query, [(0, [70, 70, 110, 110]), (1, [10, 10, 50, 50])]), self.path)
        blank, partial = result["matches"]
        self.assertEqual(blank["type_matching"]["value_rankings"], [])
        self.assertEqual(blank["number_matching"]["value_rankings"], [])
        self.assertEqual(partial["number_matching"]["value_rankings"], [])
        self.assertTrue(partial["type_matching"]["value_rankings"])
        self.assertEqual(partial["reason_codes"], ["NO_VISIBLE_INK_UPPER"])
        for item in (blank, partial):
            self.assertEqual(item["status"], "NO_COMPLETE_COMPONENT_PAIR")
            self.assertEqual(item["ranked_code_candidates"], [])
            self.assertIsNone(item["top1_code_candidate"])

    def test_public_templates_keep_full_and_masked_scores_and_mark_source_identity_unknown(self):
        data, samples = load_library(self.path)
        before = deepcopy(data)
        valid = np.ones((32, 64), bool)
        valid[:4] = False
        masks = {s["sample_id"]: valid.copy() for s in samples}
        public = normalize_for_publication(
            data, samples, "CIRCULAR", hashlib.sha256(self.path.read_bytes()).hexdigest(),
            masks, "a"*64)
        self.assertEqual(data, before)
        path = self.path.with_name("public.json")
        path.write_text(json.dumps(public), encoding="utf-8")
        _, exported = load_library(path)
        original = match_circular_symbols(self.seed, self.inventory, self.path)
        distributed = match_circular_symbols(self.seed, self.inventory, path)
        self.assertIsNone(distributed["shares_library_source_pdf_page"])
        for a, b in zip(original["matches"], distributed["matches"]):
            self.assertEqual([(c["code"], c["score"]) for c in a["ranked_code_candidates"]],
                             [(c["code"], c["score"]) for c in b["ranked_code_candidates"]])
            self.assertEqual(a["top_score_tied_codes"], b["top_score_tied_codes"])
            self.assertIsNone(b["exact_library_source_observation"])
        query = exported[0]["image"]
        private_masked = [
            {**s, "image": cv2.resize(s["image"], (64, 32), interpolation=cv2.INTER_NEAREST),
             "valid": masks[s["sample_id"]]} for s in samples]
        for kind in ("TYPE", "NUMBER"):
            a, diagnostics_a = rank_component(query, valid, private_masked, kind)
            b, diagnostics_b = rank_component(query, valid, exported, kind)
            self.assertEqual([(v["value"], v["score"]) for v in a["value_rankings"]],
                             [(v["value"], v["score"]) for v in b["value_rankings"]])
            np.testing.assert_array_equal(diagnostics_a, diagnostics_b)
        for change in ("source", "pixels", "mask"):
            invalid = deepcopy(public)
            if change == "source":
                invalid["samples"][0]["source"] = {"center_native": [1, 2]}
            elif change == "pixels":
                invalid["samples"][0]["ink_u8"][0][0] = 256
            else:
                invalid["samples"][0]["valid_mask"][0] = "x"*64
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare_public_library(invalid, "CIRCULAR")

    def test_equal_scores_preserve_all_tied_codes_without_promoting_a_decision(self):
        with patch("floorplan_change.circular_symbol_library._score", return_value=.5):
            result = match_circular_symbols(self.seed, self.inventory, self.path)
        for match in result["matches"]:
            self.assertEqual(match["top_score_tied_codes"], ["PW/1", "PW/5", "WD/1", "WD/5"])
            self.assertEqual(match["code_matching_margin"], 0.)
            self.assertEqual(match["status"], "RANKED_UNCLASSIFIED")
            self.assertEqual(len(match["type_matching"]["sample_rankings"]), 3)
            self.assertIsNone(match["grounded_opening_id"])

    def test_invalid_library_pixels_and_source_dimensions_are_explicit_errors(self):
        for change, message in (("bad-pixels", "grayscale pixels"),
                                ("bad-source", "source frame"), ("duplicate", "unique")):
            with self.subTest(change=change):
                library = deepcopy(self.library)
                if change == "bad-pixels":
                    library["samples"][0]["frame_gray"][0][0] = 256
                elif change == "bad-source":
                    library["samples"][0]["source"]["half"] = "upper"
                else:
                    library["samples"].append(deepcopy(library["samples"][0]))
                self.path.write_text(json.dumps(library), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_library(self.path)

    def test_review_and_inventory_must_belong_to_the_query_frame(self):
        with self.assertRaisesRegex(ValueError, "source drawing frame"):
            build_library(self.seed, self.inventory, {**self.review, "source_frame_id": "other"})
        with self.assertRaisesRegex(ValueError, "same drawing frame"):
            match_circular_symbols(self.seed, {**self.inventory, "source_sha256": "other"}, self.path)
        invalid = deepcopy(self.inventory)
        invalid["circles"].append(deepcopy(invalid["circles"][0]))
        with self.assertRaisesRegex(ValueError, "unique"):
            match_circular_symbols(self.seed, invalid, self.path)


if __name__ == "__main__":
    unittest.main()
