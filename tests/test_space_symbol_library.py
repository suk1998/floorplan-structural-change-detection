import json
import hashlib
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import fitz
import numpy as np

from floorplan_change.contracts import DrawingFrame
from floorplan_change.coordinates import transform_points
from floorplan_change.space_symbol_library import (
    _score, build_library, extend_library, load_library, match_space_symbols,
)
from floorplan_change.ui.pdf_loader import load_frame_bytes
from floorplan_change.public_symbol_library import normalize_for_publication, prepare_public_library


def graph(frame, boxes):
    return {
        "frame_id": frame.frame_id, "role": frame.role,
        "coordinate_id": frame.native_coordinate.coordinate_id,
        "source_sha256": frame.source_sha256, "page_index": frame.page_index,
        "boxed_label_observations": {"frames": [
            {"frame_id": frame.frame_id, "frame_role": frame.role,
             "coordinate_id": frame.native_coordinate.coordinate_id,
             "label_frame_observation_id": identifier, "bbox": bounds}
            for identifier, bounds in boxes
        ]},
    }


class SpaceSymbolLibraryTests(unittest.TestCase):
    def setUp(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        for y, number in ((25, "1"), (55, "2")):
            cv2.putText(image, "A", (10, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
            cv2.putText(image, number, (40, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
        self.seed = DrawingFrame("seed", "REFERENCE", "IMAGE", "seed-hash",
                                 None, 100, 100, None, 0, image)
        self.seed_graph = graph(self.seed, [("one", [5, 5, 70, 29]), ("two", [5, 35, 70, 59])])
        self.annotations = {"frame_id": "seed", "samples": [
            {"label_frame_observation_id": "one", "label": "침실1",
             "identifier_start_x_native": 35},
            {"label_frame_observation_id": "two", "label": "침실2",
             "identifier_start_x_native": 35},
        ]}

    def test_components_are_reusable_by_each_role_without_ocr_or_seed_frame(self):
        library = build_library(self.seed, self.seed_graph, self.annotations)
        self.assertEqual([(x["kind"], x["value"]) for x in library["samples"]],
                         [("SPACE_TYPE", "침실"), ("IDENTIFIER", "1"),
                          ("SPACE_TYPE", "침실"), ("IDENTIFIER", "2")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "library.json"
            path.write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
            for role in ("REFERENCE", "TARGET"):
                image = np.full((100, 100, 3), 255, np.uint8)
                image[5:29, 5:70] = self.seed.image[35:59, 5:70]
                frame = DrawingFrame(role.lower(), role, "IMAGE", role + "-hash",
                                     None, 100, 100, None, 0, image)
                own_graph = graph(frame, [("query", [5, 5, 70, 29]),
                                          ("blank", [5, 65, 70, 90])])
                result = match_space_symbols(frame, own_graph, path)
                match, blank = result["matches"]
                top = match["ranked_candidates"][0]
                self.assertEqual(top["label"], "침실2")
                self.assertEqual(top["space_type"]["value"], "침실")
                self.assertEqual(top["identifier"]["value"], "2")
                self.assertIn("sample_id", top["space_type"])
                self.assertIn("sample_id", top["identifier"])
                self.assertEqual(match["status"], "UNRESOLVED")
                self.assertEqual(blank["ranked_candidates"], [])
                self.assertEqual(blank["reason_codes"], ["NO_VISIBLE_INK"])
                solid = np.full((100, 100, 3), 255, np.uint8)
                solid[10:20, 10:60] = 0
                solid_frame = DrawingFrame("solid", role, "IMAGE", "solid-hash",
                                           None, 100, 100, None, 0, solid)
                solid_match = match_space_symbols(
                    solid_frame, graph(solid_frame, [("solid-box", [5, 5, 70, 29])]), path)
                self.assertEqual(solid_match["matches"][0]["reason_codes"],
                                 ["NO_COMPATIBLE_COMPONENT_SPLIT"])
            with self.assertRaisesRegex(ValueError, "same drawing frame"):
                match_space_symbols(frame, self.seed_graph, path)

    def test_numbered_seed_requires_explicit_split_and_nonempty_components(self):
        sample = dict(self.annotations["samples"][0])
        del sample["identifier_start_x_native"]
        with self.assertRaisesRegex(ValueError, "split coordinate"):
            build_library(self.seed, self.seed_graph, {"frame_id": "seed", "samples": [sample]})
        sample["identifier_start_x_native"] = 67
        with self.assertRaisesRegex(ValueError, "no visible ink"):
            build_library(self.seed, self.seed_graph, {"frame_id": "seed", "samples": [sample]})

    def test_invalid_library_is_rejected(self):
        library = build_library(self.seed, self.seed_graph, self.annotations)
        library["samples"][0]["mask"] = ["00", "0"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "library.json"
            path.write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid library component mask"):
                load_library(path)

    def test_existing_samples_cannot_be_added_twice(self):
        library = build_library(self.seed, self.seed_graph, self.annotations)
        with self.assertRaisesRegex(ValueError, "already exists"):
            extend_library(library, library)
        first = {**library, "samples": library["samples"][:2]}
        second = {**library, "samples": library["samples"][2:]}
        self.assertEqual(extend_library(first, second)["samples"], library["samples"])

    def test_public_templates_keep_rankings_without_source_pixels_or_coordinates(self):
        library = build_library(self.seed, self.seed_graph, self.annotations)
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original.json"
            original.write_text(json.dumps(library), encoding="utf-8")
            data, prepared = load_library(original)
            before = deepcopy(data)
            public = normalize_for_publication(
                data, prepared, "SPACE", hashlib.sha256(original.read_bytes()).hexdigest())
            self.assertEqual(data, before)
            published = Path(directory) / "public.json"
            published.write_text(json.dumps(public), encoding="utf-8")
            old = match_space_symbols(self.seed, self.seed_graph, original)
            new = match_space_symbols(self.seed, self.seed_graph, published)
            for a, b in zip(old["matches"], new["matches"]):
                self.assertEqual([(c["label"], c["score"]) for c in a["ranked_candidates"]],
                                 [(c["label"], c["score"]) for c in b["ranked_candidates"]])
                self.assertEqual(a["status"], b["status"])
            for sample in public["samples"]:
                self.assertNotIn("source", sample)
                self.assertNotIn("mask", sample)
                self.assertNotIn("frame_mask", sample)
            public["samples"][0]["source"] = {"input_bbox_native": [1, 2, 3, 4]}
            with self.assertRaisesRegex(ValueError, "source geometry"):
                prepare_public_library(public, "SPACE")
            with self.assertRaisesRegex(ValueError, "original reviewed"):
                extend_library(before, public)

    def test_frame_normalization_does_not_apply_aspect_penalty(self):
        query = np.ones((3, 5), dtype=bool)
        template = np.ones((4, 14), dtype=bool)
        self.assertAlmostEqual(_score(query, template, "SPACE_TYPE"), 1.0, places=6)
        self.assertAlmostEqual(_score(query, template, "IDENTIFIER"), 1.0, places=6)

    def test_threshold_keeps_tied_candidates_and_unresolved_observations(self):
        library = build_library(self.seed, self.seed_graph, self.annotations)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "library.json"
            path.write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
            own_graph = graph(self.seed, [("query", [5, 5, 70, 29]),
                                          ("blank", [5, 65, 70, 90])])
            with patch("floorplan_change.space_symbol_library._score", return_value=.556):
                result = match_space_symbols(self.seed, own_graph, path)
            match, blank = result["matches"]
            self.assertEqual(match["status"], "REVIEW_CANDIDATE")
            self.assertEqual(match["margin_to_next_label"], 0)
            self.assertEqual(len(result["spatial_symbol_map"]["symbols"]), 1)
            symbol = result["spatial_symbol_map"]["symbols"][0]
            self.assertEqual(symbol["label_frame_observation_id"], "query")
            self.assertEqual(symbol["location"]["bbox_native"], [5, 5, 70, 29])
            self.assertEqual(symbol["location"]["coordinate_id"], self.seed.native_coordinate.coordinate_id)
            self.assertEqual(symbol["ontology_candidate"]["space_type_iri"],
                             "https://example.org/fpue/understanding/0.5#SpaceType_Bedroom")
            self.assertIsNone(symbol["grounded_space_id"])
            self.assertEqual(blank["reason_codes"], ["NO_VISIBLE_INK"])
            self.assertEqual(result["spatial_symbol_map"]["unresolved_observations"][0], blank)
            self.assertEqual(blank["source_observation"], own_graph["boxed_label_observations"]["frames"][1])
            with patch("floorplan_change.space_symbol_library._score", return_value=.555999):
                below = match_space_symbols(self.seed, own_graph, path)
            self.assertEqual(below["matches"][0]["reason_codes"], ["LOW_SIMILARITY"])
            self.assertIsNone(below["matches"][0]["canonical_space_candidate"])
            self.assertTrue(below["matches"][0]["ranked_candidates"])
            self.assertEqual(len(below["spatial_symbol_map"]["unresolved_observations"]), 2)

    def test_pdf_symbol_location_uses_native_to_page_transform(self):
        library = build_library(self.seed, self.seed_graph, {"frame_id": "seed", "samples": [
            {"label_frame_observation_id": "one", "label": "거실"},
        ]})
        with fitz.open() as pdf:
            page = pdf.new_page(width=100, height=100)
            page.insert_text((10, 30), "A 2", fontsize=18)
            page.set_rotation(90)
            data = pdf.tobytes()
        frame = load_frame_bytes(data, "test.pdf", "TARGET", zoom=2)
        bounds = [1, 1, frame.width-1, frame.height-1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "library.json"
            path.write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
            with patch("floorplan_change.space_symbol_library._score", return_value=.7):
                result = match_space_symbols(frame, graph(frame, [("pdf-box", bounds)]), path)
        location = result["spatial_symbol_map"]["symbols"][0]["location"]
        x1, y1, x2, y2 = bounds
        expected = transform_points([(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
                                    frame.pdf_metadata.native_to_page)
        np.testing.assert_allclose(location["pdf_page_polygon"], expected)
        self.assertEqual(location["pdf_page_coordinate_id"],
                         frame.pdf_metadata.native_to_page.destination.coordinate_id)

    def test_frame_masks_must_match_existing_components(self):
        library = build_library(self.seed, self.seed_graph, self.annotations)
        del library["samples"][0]["frame_mask"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "library.json"
            path.write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing its frame mask"):
                load_library(path)
            library["samples"][0]["frame_mask"] = ["11", "11"]
            path.write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_library(path)


if __name__ == "__main__":
    unittest.main()
